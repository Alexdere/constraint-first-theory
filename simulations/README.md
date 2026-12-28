# Simulations (`simulations/`)

Pure **Python 3.12+ standard library** simulation suite implementing all five stages of v0.1 §16. No external packages (`numpy`, `scipy`, `sympy`, etc.) are required.

## Running

```bash
# Run all stages end-to-end, verify 26/26 assertions, and merge results/all_results.json
python3 simulations/run_all.py

# Re-run verification and merge using existing stage*.json outputs (< 0.2s)
python3 simulations/run_all.py --skip-run

# Or run any individual stage directly
python3 simulations/stage1_discrete_universe.py
python3 simulations/stage2_graph_locality.py
python3 simulations/stage3_continuum_emergence.py
python3 simulations/stage4_5_interactions.py
```

All scripts resolve output paths relative to `__file__` and write cleanly to `../results/`.

## Stage Overview & Numerical Methods

| Script | Typical Runtime | Method | Output |
| :--- | :---: | :--- | :--- |
| [`stage1_discrete_universe.py`](./stage1_discrete_universe.py) | ~0.1s | Exhaustive enumeration of Ω={0,1}⁸ (256 states → 36 ℤ₈ shift classes); ECA Rules 232, 184, 54, 30; exact 3,472-intersection ensemble census (`k=1..5`) over 14 non-redundant local rules. | `results/stage1.json` |
| [`stage2_graph_locality.py`](./stage2_graph_locality.py) | ~23.2s | 64-node unitary Schrödinger propagation via 4th-order Runge-Kutta (`dt=0.004`, norm drift `1.46e-10 < 1e-9`) comparing broadband (`J_E=2.0`) and narrowband (`J_E=1.0`, Tamm bound state) baths, plus Fermi golden rule `δ` sweep. | `results/stage2.json` |
| [`stage3_continuum_emergence.py`](./stage3_continuum_emergence.py) | ~1.2s | Evolves two *free linear* 1D Klein-Gordon fields `(ψ₁, ψ₂)` directly in ℝ² (`N_x=401, dx=0.1, dt=0.02`, Neumann BCs) with exact **symplectic RATTLE** enforcing `ψ₁²+ψ₂²=1` (never integrates scalar `φ`). | `results/stage3.json` |
| [`stage4_5_interactions.py`](./stage4_5_interactions.py) | ~2.0s | Same RATTLE solver on `N_x=481` (`x∈[-24,24]`) for static/dynamic KK & K–K̄ interactions, `μ=1→2` scaling collapse, and exact Dirichlet-kernel mode-sum discrete Casimir (`M=240, 1200`) vs. incoherent shadowing. | `results/stage4_5.json` |
| [`run_all.py`](./run_all.py) | ~26.5s | Orchestrates all 4 scripts, checks **26 cross-stage assertions**, and writes merged `results/all_results.json`. | `results/all_results.json` |

## Cross-Stage Assertions Checked by `run_all.py` (26 Total)
- **Stage I (5):** 36 shift classes; 12/12 internal checks; both funnels hit ∅ at step 6; compatibility drops monotonically (`1.000 → 0.492`).
- **Stage II (7):** RK4 norm drift `< 1e-9` (`dt=0.004`); broadband open escape `P_S(24) < 0.05`; open-port CLS `P_S > 0.999999` & `max|ψ_E| < 1e-12`; strong gradient breaks CLS (`κ > 0.80`); `O_grav == 1.0`; FGR slope `2.00 ± 0.02`.
- **Stage III (7):** Dispersion control peak drop `> 80%`; kink mass error `< 0.3%`, constraint error `< 1e-12`, profile drift `< 2e-3`; perturbed kink core retention `> 92%`; breather mass error `< 0.3%` & core retention `> 97%` after `3T_B`.
- **Stages IV–V (7):** KK repulsion `R(22) > 8.5`; K–K̄ capture (`R_min < 2`, core `> 99%`); `μ=2` kink mass error `< 0.4%`; scaling collapse `< 1e-10`; Casimir `M=240` finite-box error `< 1.0%`; `M=1200` error vs `π/24` `< 0.5%`; shadowing exponent `== 0.0`.
