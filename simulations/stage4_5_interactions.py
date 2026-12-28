#!/usr/bin/env python3
"""
Constraint-First Theory v0.2 — Stages IV & V
Emergent Inter-Object Forces from Pure Constraint & Negative-Force Discrimination.

Pure Python 3.12 standard library only (no numpy/scipy/sympy).

Part A: Two FREE, linear, non-interacting 1D Klein-Gordon fields Psi = (psi_1, psi_2)
with bare masses m_1 < m_2, coupled ONLY by the pointwise holonomic circle constraint
    C_circle: psi_1(x,t)^2 + psi_2(x,t)^2 = 1.
Evolved directly in R^2 via the symplectic RATTLE Lagrange-multiplier integrator
(NO scalar Sine-Gordon equation is ever integrated).

Part B: Discrimination of v0.1 §11's two negative-force mechanisms:
  - H3a: Excluded modal configurations (1D discrete Casimir force ~ -pi / (24 L^2)).
  - H3b: Missing opposing influence (1D incoherent flux shadowing ~ L^0).
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Linear regression helper
# ---------------------------------------------------------------------------

def linear_regression(xs: List[float], ys: List[float]) -> Dict[str, float]:
    """Ordinary least squares fit y = slope * x + intercept."""
    n = len(xs)
    assert n >= 2 and n == len(ys)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (sse / sst if sst > 0.0 else 0.0)
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
    }


def downsample_list(arr: List[float], target_n: int) -> List[float]:
    """Evenly sample target_n points including both endpoints."""
    n = len(arr)
    if target_n >= n:
        return [float(v) for v in arr]
    out: List[float] = []
    for k in range(target_n):
        idx = int(round(k * (n - 1) / (target_n - 1)))
        out.append(float(arr[idx]))
    return out


# ---------------------------------------------------------------------------
# Free 2-field Klein-Gordon + S^1 RATTLE solver
# ---------------------------------------------------------------------------

def make_grid(x_min: float, x_max: float, nx: int) -> Tuple[List[float], List[float], float]:
    dx = (x_max - x_min) / (nx - 1)
    xs = [x_min + j * dx for j in range(nx)]
    ws = [dx] * nx
    ws[0] = 0.5 * dx
    ws[-1] = 0.5 * dx
    return xs, ws, dx


def laplacian_neumann(psi: List[float], inv_dx2: float) -> List[float]:
    """Second-order spatial Laplacian with homogeneous Neumann BCs d_x psi = 0."""
    n = len(psi)
    lap = [0.0] * n
    lap[0] = 2.0 * (psi[1] - psi[0]) * inv_dx2
    for j in range(1, n - 1):
        lap[j] = (psi[j + 1] - 2.0 * psi[j] + psi[j - 1]) * inv_dx2
    lap[n - 1] = 2.0 * (psi[n - 2] - psi[n - 1]) * inv_dx2
    return lap


def compute_free_accel(
    p1: List[float], p2: List[float], m1_sq: float, m2_sq: float, inv_dx2: float
) -> Tuple[List[float], List[float]]:
    """Unconstrained FREE linear Klein-Gordon acceleration: F^free_a = d_xx psi_a - m_a^2 psi_a."""
    n = len(p1)
    f1 = [0.0] * n
    f2 = [0.0] * n
    f1[0] = 2.0 * (p1[1] - p1[0]) * inv_dx2 - m1_sq * p1[0]
    f2[0] = 2.0 * (p2[1] - p2[0]) * inv_dx2 - m2_sq * p2[0]
    for j in range(1, n - 1):
        f1[j] = (p1[j + 1] - 2.0 * p1[j] + p1[j - 1]) * inv_dx2 - m1_sq * p1[j]
        f2[j] = (p2[j + 1] - 2.0 * p2[j] + p2[j - 1]) * inv_dx2 - m2_sq * p2[j]
    f1[n - 1] = 2.0 * (p1[n - 2] - p1[n - 1]) * inv_dx2 - m1_sq * p1[n - 1]
    f2[n - 1] = 2.0 * (p2[n - 2] - p2[n - 1]) * inv_dx2 - m2_sq * p2[n - 1]
    return f1, f2


def compute_energy_density(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    m1_sq: float,
    m2_sq: float,
    dx: float,
    ws: List[float],
) -> Tuple[List[float], float]:
    """
    Exact discrete excess energy density e_j above the vacuum (+1, 0) such that
    sum_j w_j * e_j equals the exact discrete Hamiltonian conserved by RATTLE.

    Link gradient energies 0.5 * ((Delta psi)/dx)^2 * dx are split evenly to
    the two adjacent sites; on-site kinetic and potential excess energies are
    weighted by trapezoidal weights w_j.
    """
    n = len(p1)
    inv_dx = 1.0 / dx
    site_e = [0.0] * n
    for j in range(n):
        site_e[j] = 0.5 * ws[j] * (
            v1[j] * v1[j]
            + v2[j] * v2[j]
            + m1_sq * p1[j] * p1[j]
            + m2_sq * p2[j] * p2[j]
            - m1_sq
        )
    half_dx = 0.5 * dx
    for j in range(n - 1):
        g1 = (p1[j + 1] - p1[j]) * inv_dx
        g2 = (p2[j + 1] - p2[j]) * inv_dx
        link_e_half = 0.5 * half_dx * (g1 * g1 + g2 * g2)
        site_e[j] += link_e_half
        site_e[j + 1] += link_e_half
    e_density = [site_e[j] / ws[j] for j in range(n)]
    total_e = sum(site_e)
    return e_density, total_e


def compute_lagrange_multiplier(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
) -> List[float]:
    """
    Instantaneous constraint multiplier lambda(x,t) enforcing |Psi|^2 = 1:
        Psi_tt = F^free(Psi) + lambda * Psi
    Dotting with Psi and using Psi . Psi_tt = -|V|^2 yields:
        lambda = -|V|^2 - Psi . F^free(Psi)
               = -|V|^2 + |d_x Psi|^2 + m_1^2 psi_1^2 + m_2^2 psi_2^2
    """
    n = len(p1)
    lam = [0.0] * n
    for j in range(n):
        v_sq = v1[j] * v1[j] + v2[j] * v2[j]
        lam[j] = -v_sq - (p1[j] * f1[j] + p2[j] * f2[j])
    return lam


def rattle_step(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
    m1_sq: float,
    m2_sq: float,
    inv_dx2: float,
    dt: float,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float], float]:
    """One exact symplectic RATTLE step on S^1 for two free linear KG fields."""
    n = len(p1)
    half_dt = 0.5 * dt
    inv_dt = 1.0 / dt

    np1 = [0.0] * n
    np2 = [0.0] * n
    vbar1 = [0.0] * n
    vbar2 = [0.0] * n

    for j in range(n):
        w1 = p1[j] + dt * (v1[j] + half_dt * f1[j])
        w2 = p2[j] + dt * (v2[j] + half_dt * f2[j])
        dot_wp = w1 * p1[j] + w2 * p2[j]
        w_sq = w1 * w1 + w2 * w2
        disc = dot_wp * dot_wp - (w_sq - 1.0)
        if disc < 0.0:
            disc = 0.0
        # Exact root near alpha = 0 (since dot_wp ≈ +1)
        alpha = -dot_wp + math.sqrt(disc)
        q1 = w1 + alpha * p1[j]
        q2 = w2 + alpha * p2[j]
        np1[j] = q1
        np2[j] = q2
        vbar1[j] = (q1 - p1[j]) * inv_dt
        vbar2[j] = (q2 - p2[j]) * inv_dt

    nf1, nf2 = compute_free_accel(np1, np2, m1_sq, m2_sq, inv_dx2)

    nv1 = [0.0] * n
    nv2 = [0.0] * n
    max_cerr = 0.0
    for j in range(n):
        vt1 = vbar1[j] + half_dt * nf1[j]
        vt2 = vbar2[j] + half_dt * nf2[j]
        dot_vp = vt1 * np1[j] + vt2 * np2[j]
        nv1[j] = vt1 - dot_vp * np1[j]
        nv2[j] = vt2 - dot_vp * np2[j]
        cerr = abs(np1[j] * np1[j] + np2[j] * np2[j] - 1.0)
        if cerr > max_cerr:
            max_cerr = cerr

    return np1, np2, nv1, nv2, nf1, nf2, max_cerr


def verlet_step_free(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    f1: List[float],
    f2: List[float],
    m1_sq: float,
    m2_sq: float,
    inv_dx2: float,
    dt: float,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float]]:
    """Unconstrained velocity-Verlet step (C_circle OFF control)."""
    n = len(p1)
    half_dt = 0.5 * dt
    np1 = [p1[j] + dt * (v1[j] + half_dt * f1[j]) for j in range(n)]
    np2 = [p2[j] + dt * (v2[j] + half_dt * f2[j]) for j in range(n)]
    nf1, nf2 = compute_free_accel(np1, np2, m1_sq, m2_sq, inv_dx2)
    nv1 = [v1[j] + half_dt * (f1[j] + nf1[j]) for j in range(n)]
    nv2 = [v2[j] + half_dt * (f2[j] + nf2[j]) for j in range(n)]
    return np1, np2, nv1, nv2, nf1, nf2


def init_single_kink(xs: List[float], mu: float, x0: float = 0.0) -> Tuple[List[float], List[float]]:
    p1 = []
    p2 = []
    for x in xs:
        theta = 2.0 * math.atan(math.exp(mu * (x - x0)))
        p1.append(math.cos(theta))
        p2.append(math.sin(theta))
    return p1, p2


def init_pair(
    xs: List[float], mu: float, sep: float, kind: str
) -> Tuple[List[float], List[float]]:
    """
    Initialize kink-kink ('KK') or kink-antikink ('KbarK') superposition ansatz:
      theta_KK    = 2 atan(e^{mu(x+R/2)}) + 2 atan(e^{mu(x-R/2)}) - pi
      theta_KbarK = 2 atan(e^{mu(x+R/2)}) - 2 atan(e^{mu(x-R/2)})
    """
    p1 = []
    p2 = []
    half_r = 0.5 * sep
    for x in xs:
        th1 = 2.0 * math.atan(math.exp(mu * (x + half_r)))
        th2 = 2.0 * math.atan(math.exp(mu * (x - half_r)))
        if kind == "KK":
            th = th1 + th2 - math.pi
        elif kind == "KbarK":
            th = th1 - th2
        else:
            raise ValueError(f"Unknown pair kind: {kind}")
        p1.append(math.cos(th))
        p2.append(math.sin(th))
    return p1, p2


def half_space_centroids(
    xs: List[float], ws: List[float], e_density: List[float]
) -> Tuple[float, float, float, float]:
    """Return (x_L, x_R, E_L, E_R) using excess energy density on x < 0 and x > 0."""
    num_l = 0.0
    den_l = 0.0
    num_r = 0.0
    den_r = 0.0
    for x, w, e in zip(xs, ws, e_density):
        we = w * e
        if x < 0.0:
            num_l += x * we
            den_l += we
        elif x > 0.0:
            num_r += x * we
            den_r += we
    x_l = num_l / den_l if den_l > 0.0 else 0.0
    x_r = num_r / den_r if den_r > 0.0 else 0.0
    return x_l, x_r, den_l, den_r


def core_energy_fraction(
    xs: List[float], ws: List[float], e_density: List[float], radius: float
) -> float:
    total = 0.0
    core = 0.0
    for x, w, e in zip(xs, ws, e_density):
        we = w * e
        total += we
        if abs(x) <= radius:
            core += we
    return core / total if total > 0.0 else 0.0


def midline_force_on_left(
    p1: List[float],
    p2: List[float],
    v1: List[float],
    v2: List[float],
    m1_sq: float,
    m2_sq: float,
    dx: float,
) -> float:
    """
    Exact momentum-flux force F_L = dP_L/dt evaluated at the symmetry plane x = 0:
        F_L(0) = -0.5 * |V(0)|^2 - 0.5 * |d_x Psi(0)|^2
                 + 0.5 * (m_1^2 psi_1(0)^2 + m_2^2 psi_2(0)^2 - m_1^2)
    Positive F_L pushes the left soliton toward +x (attraction).
    Negative F_L pushes the left soliton toward -x (repulsion).
    """
    mid = len(p1) // 2
    v_sq = v1[mid] * v1[mid] + v2[mid] * v2[mid]
    dp1 = (p1[mid + 1] - p1[mid - 1]) / (2.0 * dx)
    dp2 = (p2[mid + 1] - p2[mid - 1]) / (2.0 * dx)
    grad_sq = dp1 * dp1 + dp2 * dp2
    pot_ex = m1_sq * p1[mid] * p1[mid] + m2_sq * p2[mid] * p2[mid] - m1_sq
    return -0.5 * v_sq - 0.5 * grad_sq + 0.5 * pot_ex


# ---------------------------------------------------------------------------
# Part A: Static potentials, dynamics, and Stage V scaling
# ---------------------------------------------------------------------------

def run_static_potential_scan(
    m1: float,
    m2: float,
    x_min: float,
    x_max: float,
    nx: int,
    separations: List[float],
) -> Dict:
    mu = math.sqrt(m2 * m2 - m1 * m1)
    m1_sq = m1 * m1
    m2_sq = m2 * m2
    xs, ws, dx = make_grid(x_min, x_max, nx)

    # Single kink rest energy
    k1, k2 = init_single_kink(xs, mu, x0=0.0)
    zeros = [0.0] * nx
    _, m_kink_num = compute_energy_density(k1, k2, zeros, zeros, m1_sq, m2_sq, dx, ws)
    m_kink_exact = 2.0 * mu
    m_kink_rel_err = abs(m_kink_num - m_kink_exact) / m_kink_exact

    kk_points = []
    kbk_points = []
    for sep in separations:
        # Kink-Kink
        p1, p2 = init_pair(xs, mu, sep, "KK")
        _, e_kk = compute_energy_density(p1, p2, zeros, zeros, m1_sq, m2_sq, dx, ws)
        u_kk = e_kk - 2.0 * m_kink_num
        u_kk_asymp = 8.0 * mu * math.exp(-mu * sep)
        f_l_kk = midline_force_on_left(p1, p2, zeros, zeros, m1_sq, m2_sq, dx)
        kk_points.append({
            "R": sep,
            "mu_R": mu * sep,
            "E_total": e_kk,
            "U_int": u_kk,
            "U_asymp_8mu": u_kk_asymp,
            "ratio_to_8mu": u_kk / u_kk_asymp,
            "midline_F_L": f_l_kk,
            "F_L_asymp_8mu2": -8.0 * mu * mu * math.exp(-mu * sep),
        })

        # Kink-Antikink
        p1, p2 = init_pair(xs, mu, sep, "KbarK")
        _, e_kbk = compute_energy_density(p1, p2, zeros, zeros, m1_sq, m2_sq, dx, ws)
        u_kbk = e_kbk - 2.0 * m_kink_num
        u_kbk_asymp = -8.0 * mu * math.exp(-mu * sep)
        f_l_kbk = midline_force_on_left(p1, p2, zeros, zeros, m1_sq, m2_sq, dx)
        kbk_points.append({
            "R": sep,
            "mu_R": mu * sep,
            "E_total": e_kbk,
            "U_int": u_kbk,
            "U_asymp_8mu": u_kbk_asymp,
            "ratio_to_8mu": u_kbk / u_kbk_asymp,
            "midline_F_L": f_l_kbk,
            "F_L_asymp_8mu2": 8.0 * mu * mu * math.exp(-mu * sep),
        })

    # Fit log|U_int(R)| = -kappa_fit * R + log(C_fit)
    fit_kk = linear_regression(
        [pt["R"] for pt in kk_points],
        [math.log(abs(pt["U_int"])) for pt in kk_points],
    )
    fit_kbk = linear_regression(
        [pt["R"] for pt in kbk_points],
        [math.log(abs(pt["U_int"])) for pt in kbk_points],
    )

    return {
        "m1": m1,
        "m2": m2,
        "mu": mu,
        "xi_range": 1.0 / mu,
        "x_min": x_min,
        "x_max": x_max,
        "nx": nx,
        "dx": dx,
        "M_kink_num": m_kink_num,
        "M_kink_exact": m_kink_exact,
        "M_kink_rel_err": m_kink_rel_err,
        "prefactor_derivation": {
            "mapping": "Psi = (cos theta, sin theta), phi = 2 * theta",
            "effective_lagrangian": "L_eff = 0.5*theta_t^2 - 0.5*theta_x^2 - 0.5*m_1^2 - 0.5*mu^2*sin^2(theta)",
            "energy_relation": "E_phi = 4 * E_theta",
            "M_kink_theta": 2.0 * mu,
            "M_kink_phi": 8.0 * mu,
            "U_int_theta_asymp": "± 8 * mu * exp(-mu * R)",
            "U_int_phi_asymp": "± 32 * mu * exp(-mu * R)",
            "F_R_asymp": "± 8 * mu^2 * exp(-mu * R)",
            "a_R_asymp": "± 4 * mu * exp(-mu * R)",
        },
        "KK": {
            "points": kk_points,
            "decay_rate_fit": -fit_kk["slope"],
            "prefactor_C_fit": math.exp(fit_kk["intercept"]),
            "prefactor_ratio_to_8mu": math.exp(fit_kk["intercept"]) / (8.0 * mu),
            "r2": fit_kk["r2"],
        },
        "KbarK": {
            "points": kbk_points,
            "decay_rate_fit": -fit_kbk["slope"],
            "prefactor_C_fit": math.exp(fit_kbk["intercept"]),
            "prefactor_ratio_to_8mu": math.exp(fit_kbk["intercept"]) / (8.0 * mu),
            "r2": fit_kbk["r2"],
        },
    }


def run_dynamic_pair(
    kind: str,
    m1: float,
    m2: float,
    x_min: float,
    x_max: float,
    nx: int,
    dt: float,
    t_max: float,
    r0: float,
    snapshot_times: List[float],
    constraint_on: bool = True,
    snap_points: int = 121,
    ts_points: int = 101,
) -> Dict:
    mu = math.sqrt(m2 * m2 - m1 * m1)
    m1_sq = m1 * m1
    m2_sq = m2 * m2
    xs, ws, dx = make_grid(x_min, x_max, nx)
    inv_dx2 = 1.0 / (dx * dx)
    mid = nx // 2

    p1, p2 = init_pair(xs, mu, r0, kind)
    v1 = [0.0] * nx
    v2 = [0.0] * nx
    f1, f2 = compute_free_accel(p1, p2, m1_sq, m2_sq, inv_dx2)

    n_steps = int(round(t_max / dt))
    snap_step_map: Dict[int, float] = {}
    for st in snapshot_times:
        snap_step_map[int(round(st / dt))] = st

    # Time series sampling indices
    sample_steps = set(int(round(k * n_steps / (ts_points - 1))) for k in range(ts_points))
    # Early-time R(t) samples for initial acceleration fit (t <= 2.0)
    early_ts: List[Tuple[float, float, float]] = []

    e_dens, e0 = compute_energy_density(p1, p2, v1, v2, m1_sq, m2_sq, dx, ws)
    max_cerr_all = 0.0
    max_edrift_all = 0.0
    x_snap = downsample_list(xs, snap_points)

    trajectory = []
    snapshots = []
    peak_mid_e = -1.0
    t_peak_mid_e = 0.0
    min_r = float("inf")
    t_min_r = 0.0

    for step in range(n_steps + 1):
        t = step * dt
        if step in sample_steps or step in snap_step_map or t <= 2.5001:
            e_dens, e_tot = compute_energy_density(p1, p2, v1, v2, m1_sq, m2_sq, dx, ws)
            x_l, x_r, e_l, e_r = half_space_centroids(xs, ws, e_dens)
            r_val = x_r - x_l
            edrift = abs(e_tot - e0)
            if edrift > max_edrift_all:
                max_edrift_all = edrift
            if e_dens[mid] > peak_mid_e:
                peak_mid_e = e_dens[mid]
                t_peak_mid_e = t
            if r_val < min_r:
                min_r = r_val
                t_min_r = t

            if t <= 2.5001 and step % 5 == 0:
                early_ts.append((t, x_r, r_val))

            if step in sample_steps:
                lam = compute_lagrange_multiplier(p1, p2, v1, v2, f1, f2) if constraint_on else [0.0] * nx
                f_l_mid = midline_force_on_left(p1, p2, v1, v2, m1_sq, m2_sq, dx)
                c_frac6 = core_energy_fraction(xs, ws, e_dens, radius=6.0)
                c_frac8 = core_energy_fraction(xs, ws, e_dens, radius=8.0)
                trajectory.append({
                    "t": round(t, 4),
                    "x_L": x_l,
                    "x_R": x_r,
                    "R": r_val,
                    "E_total": e_tot,
                    "E_mid": e_dens[mid],
                    "psi1_mid": p1[mid],
                    "psi2_mid": p2[mid],
                    "lambda_mid": lam[mid],
                    "F_L_mid": f_l_mid,
                    "core_frac_6": c_frac6,
                    "core_frac_8": c_frac8,
                })

            if step in snap_step_map:
                lam = compute_lagrange_multiplier(p1, p2, v1, v2, f1, f2) if constraint_on else [0.0] * nx
                snapshots.append({
                    "t": round(t, 4),
                    "x": x_snap,
                    "psi1": downsample_list(p1, snap_points),
                    "psi2": downsample_list(p2, snap_points),
                    "E": downsample_list(e_dens, snap_points),
                    "lambda": downsample_list(lam, snap_points),
                })

        if step < n_steps:
            if constraint_on:
                p1, p2, v1, v2, f1, f2, cerr = rattle_step(
                    p1, p2, v1, v2, f1, f2, m1_sq, m2_sq, inv_dx2, dt
                )
                if cerr > max_cerr_all:
                    max_cerr_all = cerr
            else:
                p1, p2, v1, v2, f1, f2 = verlet_step_free(
                    p1, p2, v1, v2, f1, f2, m1_sq, m2_sq, inv_dx2, dt
                )

    # Measure initial acceleration from quadratic fit x_R(t) = x_R(0) + 0.5 * a_R * t^2
    # Use t in [0, 1.5]
    t2_vals = [0.5 * t * t for (t, _, _) in early_ts if t <= 1.5001]
    dxr_vals = [xr - early_ts[0][1] for (t, xr, _) in early_ts if t <= 1.5001]
    acc_fit = linear_regression(t2_vals, dxr_vals)
    a_r_num = acc_fit["slope"]
    # Also compute instantaneous midline acceleration at t = 0: F_R(0) / M_kink
    f_l_0 = trajectory[0]["F_L_mid"]
    f_r_0 = -f_l_0
    sign = 1.0 if kind == "KK" else -1.0
    a_r_analytic_asymp = sign * 4.0 * mu * math.exp(-mu * r0)
    f_r_analytic_asymp = sign * 8.0 * mu * mu * math.exp(-mu * r0)
    a_r_from_midline_flux = f_r_0 / (2.0 * mu)

    # Check monotonicity for KK
    rs = [pt["R"] for pt in trajectory]
    monotonic_sep = all(rs[i + 1] >= rs[i] - 1e-9 for i in range(len(rs) - 1))

    # Count post-collision oscillations of psi2_mid (sign changes) for KbarK
    psi2_mids = [pt["psi2_mid"] for pt in trajectory if pt["t"] >= 10.0]
    e_mids_post = [pt["E_mid"] for pt in trajectory if pt["t"] >= 13.5]
    mid_extrema_count = 0
    for i in range(1, len(e_mids_post) - 1):
        if (e_mids_post[i] > e_mids_post[i - 1] and e_mids_post[i] > e_mids_post[i + 1]) or (
            e_mids_post[i] < e_mids_post[i - 1] and e_mids_post[i] < e_mids_post[i + 1]
        ):
            mid_extrema_count += 1

    return {
        "kind": kind,
        "constraint_on": constraint_on,
        "R0": r0,
        "t_max": t_max,
        "dt": dt,
        "E0": e0,
        "R_initial": trajectory[0]["R"],
        "R_final": trajectory[-1]["R"],
        "R_min": min_r,
        "t_R_min": t_min_r,
        "peak_E_mid": peak_mid_e,
        "t_peak_E_mid": t_peak_mid_e,
        "monotonic_separation": monotonic_sep,
        "max_constraint_error": max_cerr_all,
        "max_energy_drift": max_edrift_all,
        "max_energy_rel_drift": max_edrift_all / e0 if e0 > 0.0 else 0.0,
        "initial_force_and_accel": {
            "F_R_midline_t0": f_r_0,
            "F_R_analytic_asymp": f_r_analytic_asymp,
            "a_R_from_midline_flux": a_r_from_midline_flux,
            "a_R_quad_fit_0_to_1p5": a_r_num,
            "a_R_quad_fit_r2": acc_fit["r2"],
            "a_R_analytic_asymp": a_r_analytic_asymp,
            "ratio_quad_fit_to_asymp": a_r_num / a_r_analytic_asymp,
            "ratio_midline_flux_to_asymp": a_r_from_midline_flux / a_r_analytic_asymp,
        },
        "post_collision_core_frac_6_final": trajectory[-1]["core_frac_6"],
        "post_collision_core_frac_8_final": trajectory[-1]["core_frac_8"],
        "post_collision_E_mid_extrema": mid_extrema_count,
        "trajectory": trajectory,
        "snapshots": snapshots,
    }


# ---------------------------------------------------------------------------
# Part B: Negative-force discrimination (H3a Casimir vs H3b Shadowing)
# ---------------------------------------------------------------------------

def exact_chain_mode_sum(d: int) -> float:
    """Explicit unregularized normal-mode zero-point sum sum_{n=1}^{d-1} sin(n*pi/(2d))."""
    factor = math.pi / (2.0 * d)
    return sum(math.sin(n * factor) for n in range(1, d))


def closed_form_chain_mode_sum(d: int) -> float:
    """Exact trigonometric identity: 0.5 * cot(pi/(4d)) - 0.5."""
    return 0.5 / math.tan(math.pi / (4.0 * d)) - 0.5


def total_modes_energy(L: int, M: int, use_exact_sum: bool = True) -> float:
    j1 = (M - L) // 2
    j2 = j1 + L
    fn = exact_chain_mode_sum if use_exact_sum else closed_form_chain_mode_sum
    return fn(j1) + fn(L) + fn(M - j2)


def run_part_b() -> Dict:
    pi_over_24 = math.pi / 24.0

    # Verify exact trigonometric identity on sample lengths
    max_identity_err = max(
        abs(exact_chain_mode_sum(d) - closed_form_chain_mode_sum(d))
        for d in (8, 12, 20, 40, 100, 120)
    )
    assert max_identity_err < 1e-11, f"Mode-sum identity error {max_identity_err}"

    # H3a: M = 240 explicit unregularized mode sum
    M = 240
    Ls = list(range(8, 42, 2))
    casimir_240 = []
    for L in Ls:
        e_L = total_modes_energy(L, M, use_exact_sum=True)
        e_plus = total_modes_energy(L + 1, M, use_exact_sum=True)
        e_minus = total_modes_energy(L - 1, M, use_exact_sum=True)
        f_excl = -0.5 * (e_plus - e_minus)
        f_asymp = -pi_over_24 / (L * L)
        f_finite_box = -pi_over_24 * (1.0 / (L * L) - 4.0 / ((M - L) ** 2))
        l2_abs_f = (L * L) * abs(f_excl)
        casimir_240.append({
            "L": L,
            "j1": (M - L) // 2,
            "j2": (M - L) // 2 + L,
            "E_modes": e_L,
            "F_excl": f_excl,
            "abs_F_excl": abs(f_excl),
            "L2_abs_F": l2_abs_f,
            "F_asymp_inf": f_asymp,
            "F_euler_maclaurin_finite_box": f_finite_box,
            "rel_err_vs_inf": abs(l2_abs_f - pi_over_24) / pi_over_24,
            "rel_err_vs_finite_box": abs(f_excl - f_finite_box) / abs(f_finite_box),
        })

    fit_240 = linear_regression(
        [math.log(pt["L"]) for pt in casimir_240],
        [math.log(pt["abs_F_excl"]) for pt in casimir_240],
    )
    # Also fit against exact finite-box geometric factor g(L) = 1/L^2 - 4/(M-L)^2
    fit_240_geom = linear_regression(
        [math.log(1.0 / (pt["L"] ** 2) - 4.0 / ((M - pt["L"]) ** 2)) for pt in casimir_240],
        [math.log(pt["abs_F_excl"]) for pt in casimir_240],
    )

    # Thermodynamic limit check: M = 1200 (closed-form identity verified to < 1e-11)
    M_large = 1200
    casimir_1200 = []
    for L in Ls:
        e_plus = total_modes_energy(L + 1, M_large, use_exact_sum=False)
        e_minus = total_modes_energy(L - 1, M_large, use_exact_sum=False)
        f_excl = -0.5 * (e_plus - e_minus)
        l2_abs_f = (L * L) * abs(f_excl)
        casimir_1200.append({
            "L": L,
            "F_excl": f_excl,
            "L2_abs_F": l2_abs_f,
            "rel_err_vs_inf": abs(l2_abs_f - pi_over_24) / pi_over_24,
        })
    fit_1200 = linear_regression(
        [math.log(pt["L"]) for pt in casimir_1200],
        [math.log(abs(pt["F_excl"])) for pt in casimir_1200],
    )

    # Extract L = 20 rows
    row_20_m240 = next(pt for pt in casimir_240 if pt["L"] == 20)
    row_20_m1200 = next(pt for pt in casimir_1200 if pt["L"] == 20)

    # H3b: Incoherent 1D isotropic flux shadowing (Le Sage analog)
    alpha = 0.25
    i0 = 1.0
    shadow_points = []
    for L in Ls:
        i_outer = i0
        i_inner = (1.0 - alpha) * i0
        # Net incident-flux deficit (shadowing pressure differential) across barrier
        f_shadow_deficit = i_inner - i_outer  # = -alpha * i0 = -0.25 (distance-independent)
        # Exact two-barrier momentum transfer if each barrier absorbs fraction alpha (no reflection)
        f_shadow_absorbed = -alpha * (i_outer - i_inner)  # = -alpha^2 * i0 = -0.0625
        shadow_points.append({
            "L": L,
            "I_outer": i_outer,
            "I_inner": i_inner,
            "F_shadow": f_shadow_deficit,
            "abs_F_shadow": abs(f_shadow_deficit),
            "F_shadow_double_absorbed": f_shadow_absorbed,
        })

    fit_shadow = linear_regression(
        [math.log(pt["L"]) for pt in shadow_points],
        [math.log(pt["abs_F_shadow"]) for pt in shadow_points],
    )

    return {
        "H3a_casimir": {
            "M": M,
            "pi_over_24": pi_over_24,
            "identity_max_err": max_identity_err,
            "points": casimir_240,
            "L20_summary": row_20_m240,
            "log_log_exponent": fit_240["slope"],
            "log_log_prefactor": math.exp(fit_240["intercept"]),
            "log_log_r2": fit_240["r2"],
            "finite_box_corrected_slope": fit_240_geom["slope"],
            "finite_box_corrected_prefactor": math.exp(fit_240_geom["intercept"]),
            "finite_box_corrected_r2": fit_240_geom["r2"],
            "thermodynamic_limit_M1200": {
                "M": M_large,
                "points": casimir_1200,
                "L20_summary": row_20_m1200,
                "log_log_exponent": fit_1200["slope"],
                "log_log_prefactor": math.exp(fit_1200["intercept"]),
                "log_log_r2": fit_1200["r2"],
            },
        },
        "H3b_shadowing": {
            "alpha": alpha,
            "I_0": i0,
            "F_shadow_exact": -alpha * i0,
            "F_shadow_double_absorbed_exact": -alpha * alpha * i0,
            "points": shadow_points,
            "log_log_exponent": fit_shadow["slope"],
            "log_log_prefactor": math.exp(fit_shadow["intercept"]),
            "log_log_r2": fit_shadow["r2"],
        },
    }


# ---------------------------------------------------------------------------
# Main execution & assertions
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Constraint-First Theory v0.2 — Stages IV & V ===")

    # 1. Static potential scan at mu = 1.0 (m_1 = 1.0, m_2 = sqrt(2))
    print("\n[A1] Static interaction potential scan (mu = 1.0, dx = 0.1, N_x = 481)...")
    static_mu1 = run_static_potential_scan(
        m1=1.0,
        m2=math.sqrt(2.0),
        x_min=-24.0,
        x_max=24.0,
        nx=481,
        separations=[4.0, 5.0, 6.0, 7.0, 8.0],
    )
    print(f"  M_kink = {static_mu1['M_kink_num']:.6f} (exact {static_mu1['M_kink_exact']:.6f}, rel err {static_mu1['M_kink_rel_err']:.4%})")
    print(f"  KK  decay rate = {static_mu1['KK']['decay_rate_fit']:.5f} (R^2={static_mu1['KK']['r2']:.6f}), C_fit={static_mu1['KK']['prefactor_C_fit']:.4f} (ratio to 8mu: {static_mu1['KK']['prefactor_ratio_to_8mu']:.4f})")
    print(f"  KbK decay rate = {static_mu1['KbarK']['decay_rate_fit']:.5f} (R^2={static_mu1['KbarK']['r2']:.6f}), C_fit={static_mu1['KbarK']['prefactor_C_fit']:.4f} (ratio to 8mu: {static_mu1['KbarK']['prefactor_ratio_to_8mu']:.4f})")
    for pt in static_mu1["KK"]["points"]:
        print(f"    KK  R={pt['R']:.1f}: U_int={pt['U_int']:+.6e}, 8mu*e^-muR={pt['U_asymp_8mu']:+.6e}, ratio={pt['ratio_to_8mu']:.4f}")
    for pt in static_mu1["KbarK"]["points"]:
        print(f"    KbK R={pt['R']:.1f}: U_int={pt['U_int']:+.6e}, -8mu*e^-muR={pt['U_asymp_8mu']:+.6e}, ratio={pt['ratio_to_8mu']:.4f}")

    # 2. Dynamic Kink-Kink repulsion from rest (R0 = 5.0, t in [0, 22])
    print("\n[A2] Dynamic Kink-Kink repulsion (R0 = 5.0, t_max = 22.0, dt = 0.02)...")
    dyn_kk = run_dynamic_pair(
        kind="KK",
        m1=1.0,
        m2=math.sqrt(2.0),
        x_min=-24.0,
        x_max=24.0,
        nx=481,
        dt=0.02,
        t_max=22.0,
        r0=5.0,
        snapshot_times=[0.0, 6.0, 12.0, 22.0],
        constraint_on=True,
    )
    print(f"  R(0) = {dyn_kk['R_initial']:.4f} -> R(22) = {dyn_kk['R_final']:.4f}, monotonic={dyn_kk['monotonic_separation']}")
    print(f"  max ||Psi|^2-1| = {dyn_kk['max_constraint_error']:.3e}, max rel E drift = {dyn_kk['max_energy_rel_drift']:.3e}")
    ia = dyn_kk["initial_force_and_accel"]
    print(f"  a_R quad fit (t<=1.5) = {ia['a_R_quad_fit_0_to_1p5']:+.6f} (R^2={ia['a_R_quad_fit_r2']:.5f}), analytic 4mu e^-5 = {ia['a_R_analytic_asymp']:+.6f} (ratio={ia['ratio_quad_fit_to_asymp']:.4f})")
    print(f"  a_R from midline flux = {ia['a_R_from_midline_flux']:+.6f} (ratio={ia['ratio_midline_flux_to_asymp']:.4f})")

    # 3. Dynamic Kink-Antikink attraction & breather capture (R0 = 5.0, t in [0, 22])
    print("\n[A3] Dynamic Kink-Antikink attraction & breather capture (R0 = 5.0, t_max = 22.0, dt = 0.02)...")
    dyn_kbk = run_dynamic_pair(
        kind="KbarK",
        m1=1.0,
        m2=math.sqrt(2.0),
        x_min=-24.0,
        x_max=24.0,
        nx=481,
        dt=0.02,
        t_max=22.0,
        r0=5.0,
        snapshot_times=[0.0, 6.0, 9.24, 19.0],
        constraint_on=True,
    )
    # Predicted exact Sine-Gordon breather period from energy conservation M_B = 4*mu*eta
    mu1 = 1.0
    eta_pred = min(0.999999, dyn_kbk["E0"] / (4.0 * mu1))
    omega_pred = mu1 * math.sqrt(1.0 - eta_pred * eta_pred)
    t_breather_pred = 2.0 * math.pi / omega_pred
    dyn_kbk["predicted_breather_eta"] = eta_pred
    dyn_kbk["predicted_breather_omega"] = omega_pred
    dyn_kbk["predicted_breather_period"] = t_breather_pred

    # Compute post-collision rebound maximum R_rebound and verify inward return by t=22
    post_coll_pts = [pt for pt in dyn_kbk["trajectory"] if pt["t"] >= dyn_kbk["t_R_min"]]
    rebound_pt = max(post_coll_pts, key=lambda pt: pt["R"])
    dyn_kbk["R_rebound_max"] = rebound_pt["R"]
    dyn_kbk["t_rebound_max"] = rebound_pt["t"]

    # Extended verification (t up to 38.0) confirming full breather period & 2nd collision
    dyn_kbk_ext = run_dynamic_pair(
        kind="KbarK",
        m1=1.0,
        m2=math.sqrt(2.0),
        x_min=-24.0,
        x_max=24.0,
        nx=481,
        dt=0.02,
        t_max=38.0,
        r0=5.0,
        snapshot_times=[0.0, 9.24, 19.0, 28.0],
        constraint_on=True,
        ts_points=121,
    )
    second_coll_pts = [pt for pt in dyn_kbk_ext["trajectory"] if 22.0 <= pt["t"] <= 34.0]
    coll2_pt = max(second_coll_pts, key=lambda pt: pt["E_mid"])
    dyn_kbk["extended_breather_check"] = {
        "t_max": 38.0,
        "t_collision_1": dyn_kbk["t_peak_E_mid"],
        "peak_E_mid_1": dyn_kbk["peak_E_mid"],
        "t_rebound_max": rebound_pt["t"],
        "R_rebound_max": rebound_pt["R"],
        "t_collision_2": coll2_pt["t"],
        "peak_E_mid_2": coll2_pt["E_mid"],
        "R_min_collision_2": coll2_pt["R"],
        "measured_half_period": coll2_pt["t"] - dyn_kbk["t_peak_E_mid"],
        "measured_full_period": 2.0 * (coll2_pt["t"] - dyn_kbk["t_peak_E_mid"]),
        "predicted_full_period": t_breather_pred,
        "core_frac_8_t38": dyn_kbk_ext["post_collision_core_frac_8_final"],
        "max_constraint_error": dyn_kbk_ext["max_constraint_error"],
        "max_energy_rel_drift": dyn_kbk_ext["max_energy_rel_drift"],
    }

    print(f"  R(0) = {dyn_kbk['R_initial']:.4f} -> R_min = {dyn_kbk['R_min']:.4f} at t={dyn_kbk['t_R_min']:.2f} -> R_rebound = {rebound_pt['R']:.4f} at t={rebound_pt['t']:.2f} -> R(22) = {dyn_kbk['R_final']:.4f}")
    print(f"  peak E(0,t) = {dyn_kbk['peak_E_mid']:.4f} at t={dyn_kbk['t_peak_E_mid']:.2f}, core_frac(|x|<=6, t=22) = {dyn_kbk['post_collision_core_frac_6_final']:.4f}, core_frac(|x|<=8, t=22) = {dyn_kbk['post_collision_core_frac_8_final']:.4f}")
    print(f"  Extended breather check: 2nd collision at t={coll2_pt['t']:.2f} (peak E={coll2_pt['E_mid']:.4f}), measured T_B={2.0*(coll2_pt['t']-dyn_kbk['t_peak_E_mid']):.2f} vs analytic {t_breather_pred:.2f}")
    print(f"  max ||Psi|^2-1| = {dyn_kbk['max_constraint_error']:.3e}, max rel E drift = {dyn_kbk['max_energy_rel_drift']:.3e}")
    ia_k = dyn_kbk["initial_force_and_accel"]
    print(f"  a_R quad fit (t<=1.5) = {ia_k['a_R_quad_fit_0_to_1p5']:+.6f} (R^2={ia_k['a_R_quad_fit_r2']:.5f}), analytic -4mu e^-5 = {ia_k['a_R_analytic_asymp']:+.6f} (ratio={ia_k['ratio_quad_fit_to_asymp']:.4f})")

    # 3b. Constraint-OFF control (lambda = 0) from same KK R0 = 5.0 initial condition
    print("\n[A3b] Unconstrained control (lambda = 0, C_circle OFF) on KK initial condition...")
    dyn_free = run_dynamic_pair(
        kind="KK",
        m1=1.0,
        m2=math.sqrt(2.0),
        x_min=-24.0,
        x_max=24.0,
        nx=481,
        dt=0.02,
        t_max=12.0,
        r0=5.0,
        snapshot_times=[0.0, 12.0],
        constraint_on=False,
        ts_points=49,
    )
    print(f"  Unconstrained core_frac(|x|<=6, t=12) = {dyn_free['post_collision_core_frac_6_final']:.4f}, E_mid(t=12) = {dyn_free['trajectory'][-1]['E_mid']:.4f}, R(12) = {dyn_free['R_final']:.4f}")

    # 4. Stage V Parameter-Free Scaling Check: mu = 2.0 (m_1 = 1.0, m_2 = sqrt(5))
    print("\n[A4] Stage V scaling check (m_1 = 1.0, m_2 = sqrt(5) => mu = 2.0, dx = 0.05, N_x = 481)...")
    static_mu2 = run_static_potential_scan(
        m1=1.0,
        m2=math.sqrt(5.0),
        x_min=-12.0,
        x_max=12.0,
        nx=481,
        separations=[2.0, 2.5, 3.0, 3.5, 4.0],
    )
    print(f"  M_kink = {static_mu2['M_kink_num']:.6f} (exact {static_mu2['M_kink_exact']:.6f}, rel err {static_mu2['M_kink_rel_err']:.4%})")
    print(f"  KK  decay rate = {static_mu2['KK']['decay_rate_fit']:.5f} (R^2={static_mu2['KK']['r2']:.6f}), range xi = {1.0/static_mu2['KK']['decay_rate_fit']:.5f}")
    print(f"  KbK decay rate = {static_mu2['KbarK']['decay_rate_fit']:.5f} (R^2={static_mu2['KbarK']['r2']:.6f}), range xi = {1.0/static_mu2['KbarK']['decay_rate_fit']:.5f}")

    # Dimensionless collapse check: U_int(R; mu=2) / (2 * U_int(R/1; mu=1))
    max_collapse_diff = max(
        abs((p2["U_int"] / 2.0) - p1["U_int"]) / abs(p1["U_int"])
        for p1, p2 in zip(static_mu1["KK"]["points"], static_mu2["KK"]["points"])
    )
    print(f"  Dimensionless scaling collapse max rel diff (mu=2 vs mu=1 at same mu*R): {max_collapse_diff:.3e}")

    # 5. Part B: Negative-force discrimination
    print("\n[B] Negative-force mechanism discrimination (H3a Casimir vs H3b Shadowing)...")
    part_b = run_part_b()
    h3a = part_b["H3a_casimir"]
    h3b = part_b["H3b_shadowing"]
    l20 = h3a["L20_summary"]
    l20_1200 = h3a["thermodynamic_limit_M1200"]["L20_summary"]
    print(f"  H3a (M=240, L=20): F_excl = {l20['F_excl']:+.8f}, L^2|F| = {l20['L2_abs_F']:.8f}, pi/24 = {h3a['pi_over_24']:.8f}")
    print(f"    rel err vs inf (-pi/24L^2): {l20['rel_err_vs_inf']:.4%} (includes exact -4/(M-L)^2 = -3.31% outer-wall image term)")
    print(f"    rel err vs exact finite-box Euler-Maclaurin: {l20['rel_err_vs_finite_box']:.4%}")
    print(f"    M=240 raw log-log slope (L=8..40): {h3a['log_log_exponent']:.5f} (R^2={h3a['log_log_r2']:.6f}); slope vs geom (L^-2 - 4(M-L)^-2): {h3a['finite_box_corrected_slope']:.5f}")
    print(f"  H3a (M=1200, L=20): L^2|F| = {l20_1200['L2_abs_F']:.8f}, rel err vs inf = {l20_1200['rel_err_vs_inf']:.4%}, slope = {h3a['thermodynamic_limit_M1200']['log_log_exponent']:.5f} (R^2={h3a['thermodynamic_limit_M1200']['log_log_r2']:.6f})")
    print(f"  H3b (alpha={h3b['alpha']}, I_0={h3b['I_0']}): F_shadow = {h3b['F_shadow_exact']:+.4f}, F_abs = {h3b['F_shadow_double_absorbed_exact']:+.4f}, slope = {h3b['log_log_exponent']:.5f}")

    # -----------------------------------------------------------------------
    # Verification assertions
    # -----------------------------------------------------------------------
    assert static_mu1["M_kink_rel_err"] < 0.003, f"mu=1 M_kink error too large: {static_mu1['M_kink_rel_err']}"
    assert abs(static_mu1["KK"]["decay_rate_fit"] - 1.0) < 0.05
    assert abs(static_mu1["KbarK"]["decay_rate_fit"] - 1.0) < 0.05
    assert all(pt["U_int"] > 0.0 for pt in static_mu1["KK"]["points"])
    assert all(pt["U_int"] < 0.0 for pt in static_mu1["KbarK"]["points"])

    assert dyn_kk["max_constraint_error"] < 1e-12
    assert dyn_kk["max_energy_rel_drift"] < 1e-3
    assert dyn_kk["R_final"] > 8.5, f"KK final separation {dyn_kk['R_final']} <= 8.5"
    assert dyn_kk["monotonic_separation"], "KK separation not monotonic"

    assert dyn_kbk["max_constraint_error"] < 1e-12
    assert dyn_kbk["max_energy_rel_drift"] < 5e-3
    assert dyn_kbk["R_min"] < 1.5, f"KbarK did not collide deeply: min R = {dyn_kbk['R_min']}"
    assert dyn_kbk["R_rebound_max"] > 4.8 and dyn_kbk["R_final"] < dyn_kbk["R_rebound_max"] - 0.2, "KbarK did not rebound and turn inward"
    assert dyn_kbk["post_collision_core_frac_8_final"] > 0.99, "KbarK breather escaped!"
    assert coll2_pt["E_mid"] > 1.5, "KbarK did not execute 2nd breather collision"
    assert abs(2.0 * (coll2_pt["t"] - dyn_kbk["t_peak_E_mid"]) - t_breather_pred) / t_breather_pred < 0.05

    assert static_mu2["M_kink_rel_err"] < 0.004, f"mu=2 M_kink error too large: {static_mu2['M_kink_rel_err']}"
    assert abs(static_mu2["KK"]["decay_rate_fit"] - 2.0) < 0.10
    assert abs(static_mu2["KbarK"]["decay_rate_fit"] - 2.0) < 0.10
    assert max_collapse_diff < 1e-3

    # Casimir checks: negative (attractive), exact finite-box match < 1%, thermodynamic limit < 2%
    assert all(pt["F_excl"] < 0.0 for pt in h3a["points"])
    assert l20["rel_err_vs_finite_box"] < 0.01
    assert l20_1200["rel_err_vs_inf"] < 0.02
    assert abs(h3a["thermodynamic_limit_M1200"]["log_log_exponent"] + 2.0) < 0.03
    assert abs(h3b["F_shadow_exact"] - (-0.25)) < 1e-12
    assert abs(h3b["log_log_exponent"]) < 1e-12

    print("\nALL ASSERTIONS PASSED.")

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "stage4_5.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "metadata": {
            "worker": "forces-stage4-5",
            "theory_version": "0.2",
            "stages": ["Stage IV", "Stage V"],
            "solver": "2-field free linear Klein-Gordon + S^1 symplectic RATTLE (pure stdlib)",
            "mapping": "Psi = (cos theta, sin theta), phi = 2*theta, mu = sqrt(m_2^2 - m_1^2)",
        },
        "part_A": {
            "static_mu1": static_mu1,
            "dynamic_KK": dyn_kk,
            "dynamic_KbarK": dyn_kbk,
            "dynamic_KK_unconstrained_control": {
                "kind": dyn_free["kind"],
                "constraint_on": dyn_free["constraint_on"],
                "R0": dyn_free["R0"],
                "t_max": dyn_free["t_max"],
                "R_final": dyn_free["R_final"],
                "core_frac_6_final": dyn_free["post_collision_core_frac_6_final"],
                "E_mid_final": dyn_free["trajectory"][-1]["E_mid"],
                "trajectory": dyn_free["trajectory"],
            },
            "stage5_scaling_mu2": static_mu2,
            "dimensionless_collapse_max_rel_diff": max_collapse_diff,
        },
        "part_B": part_b,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Saved results to {out_path} ({os.path.getsize(out_path):,} bytes).")


if __name__ == "__main__":
    main()
