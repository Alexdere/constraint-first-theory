# Constraint-First Theory of Objects, Locality, and Persistence

![Verify Stage I–V](https://github.com/Alexdere/constraint-first-theory/actions/workflows/verify.yml/badge.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25868395.svg)](https://doi.org/10.5281/zenodo.25868395)
![Version](https://img.shields.io/badge/version-v0.2.1-blue)
![Python](https://img.shields.io/badge/python-3.12%2B%20stdlib%20only-brightgreen)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](./LICENSE)

**Core question:** *Can enduring objects, locality, and interactions emerge purely from restrictions on possibilities — without adding "solid marbles" or primitive force laws?*

This repository advances the working manuscript [`docs/v0.1_constraint_first_theory_2026-10-16.md`](docs/v0.1_constraint_first_theory_2026-10-16.md) into **v0.2** by:
- Restoring the four omitted structural sections (**§1** Claims Hierarchy, **§8** Confinement Mechanism Matrix, **§15** Formalization Boundary, **§18** Consolidated Symbol Glossary),
- Proving three new propositions (**Propositions 13.2–13.4**),
- Executing and verifying all five stages of the **§16 computational research program** in **zero-dependency Python 3.12**, and
- Providing both **plain-English, zero-jargon interactive visual guides** and a **technical 6-tab visual lab** in `web/`.

> **Epistemic status:** `v0.2` is a **verified classical, 1+1D prototype** — *not* yet a complete physical theory of 3+1D quantum particles, electromagnetism, or gravity. See [Where It Is vs. Where It Is NOT Yet](#where-it-is-vs-where-it-is-not-yet) below.

---

## Quick Start

### 1. Run the Complete Stage I–V Verification Suite (Zero Dependencies)
```bash
git clone https://github.com/Alexdere/constraint-first-theory.git
cd constraint-first-theory
python3 simulations/run_all.py
```
Requires only **Python 3.12+ standard library** (`numpy`/`scipy`/`sympy` are not needed). Runs all five stages end-to-end in ~26 seconds, verifies **26/26** cross-stage mathematical and physical assertions, and regenerates `results/*.json`.

### 2. Open the Interactive Visual Labs
No build step required — open [`web/index.html`](web/index.html) in any browser, or run a quick local server:
```bash
python3 -m http.server 8000 --directory web
# then open http://localhost:8000
```
- **New to the math?** Start with [`web/intuitive_constraint_guide.html`](web/intuitive_constraint_guide.html) (plain-English 4-chapter tour, compass-arrow rope, open-door wave trap, 8-light ring filter, and "what results mean *either way*").
- **Want the equations & telemetry?** Open [`web/constraint_first_visual_lab.html`](web/constraint_first_visual_lab.html) (6 tabs with verified data plots, live RATTLE PDE solver, and Propositions 13.1–13.4).

*(To host online for free: go to **Settings → Pages → Deploy from a branch**, pick `main`, and open `/web/`.)*

---

## Summary of Verified Results (v0.2 · 26/26 Assertions Passed)

| Stage | Model & Test | Standout Verified Result |
| :--- | :--- | :--- |
| **Stage I** | Finite ring Ω = {0,1}⁸ (256 states → **36** shift classes), 4 CA rules, 14-rule census | `3,472` intersections/rule. Funnels narrow to 1 class then collapse to ∅ at step 6. Conserving Rule 184 gives the most invariant sets (`1,683`) yet blocks 1-bit healing (`102` robust vs. `921` in Rule 232, `0` in R54/R30). |
| **Stage II** | 64-node unitary wave graph (RK4, `dt=0.004`, norm err `1.46e-10`) & κ_𝒫 probes | Wide-open destructive-interference CLS keeps `P_S ≡ 1.000000`, `max|ψ_E| = 0`. Discovered a **5th mechanism**: out-of-band Tamm bound state (`P_S(∞)=0.6086` at `J_E=1.0`). Gradient probes leak at Fermi golden rule rate `Γ(δ) ∝ δ^1.996` (`R²=0.999999`); `O_grav = 1.0`. |
| **Stage III** | Two *free linear* 1D Klein-Gordon fields (`m₁=1, m₂=√2`) + single constraint `ψ₁²+ψ₂²=1` (symplectic RATTLE in ℝ²) | Control disperses (`−88.41%` peak energy). Static kink: `M_K = 1.999168` (`0.0416%` vs `2μ`), `‖Ψ‖²−1 = 4.44e-16`, shakes off `99.84%` of perturbation. Trivial-vacuum breather (**H2**): `M_B = 3.199453` (`0.0171%` vs `4μη`), **`99.72%`** core retention after `3T_B`. |
| **Stages IV–V** | Emergent pair interactions (zero force terms in `L_free`), `μ=1→2` scaling, and 1D negative-force test | KK repulsion (`R: 5.022 → 10.579`, flux `a_R` ratio `0.9894`), K–K̄ capture into breather (`T_B = 37.24` vs `36.90`), `μ=1→2` collapse diff **`1.66e-13`**. Discrete Casimir (**H3a**): `−π/(24L²)` (`0.167%` at `M=1200`, slope `−2.0114`) vs. shadowing (**H3b**): exact `L⁰` (`−0.2500`). |

---

## Repository Structure

```text
constraint-first-theory/
├── docs/                  # v0.1 original, v0.2 complete manuscript, formal proofs (§1, §8, §13, §15, §18)
├── simulations/           # Pure Python 3.12 stdlib Stage I–V suite + run_all.py verifier
├── results/               # Verified JSON outputs (stage1..4_5 + merged all_results.json)
├── web/                   # Standalone interactive HTML labs (plain-English + technical)
├── .github/workflows/     # CI running Stage I–V assertions and portability checks
├── CITATION.cff           # Citation metadata
├── CONTRIBUTING.md        # Verification rules, epistemic standards, v0.3 open problems
├── LICENSE                # MIT License
└── pyproject.toml         # Python >=3.12 metadata (zero dependencies)
```

Each folder includes its own `README.md`:
- [`docs/README.md`](docs/README.md) — Reading guide & epistemic levels
- [`simulations/README.md`](simulations/README.md) — Numerical methods, runtimes & assertions
- [`results/README.md`](results/README.md) — JSON output schemas & regeneration
- [`web/README.md`](web/README.md) — Local preview & GitHub Pages setup

---

## Where It Is vs. Where It Is NOT Yet

**Working today (proven in 1D simulations & proofs):**
- A single pointwise quadratic rule on free linear fields **genuinely generates** persistent kinks, self-healing perturbation response, trivial-vacuum oscillating breathers (**H2**), emergent attraction/repulsion/capture (**H3**), and parameter-free scaling collapse.
- Wide-open destructive-interference trapping works without closing ports, and operational coupling κ_𝒫 is strictly probe-relative.
- Negative-force hypotheses (**H3a** modal exclusion `L⁻²` vs. **H3b** flux shadowing `L⁰`) are cleanly separable.

**Not solved yet (honest limits & v0.3 next questions):**
1. **3D collapse (Derrick's theorem):** Simple 1D lumps shrink or pop in 3D without extra twist/knot (Skyrme/Hopf), Q-ball spin, or gauge constraints.
2. **Long-range 1/r² forces:** Current soliton tails are short-range Yukawa (`e⁻ᶸᴿ`). Testing local phase-equivalence constraints for massless mediators is open.
3. **Lab-testable novel prediction:** Translating open-door traps and constrained wavearrays into tabletop photonic/acoustic tests that go beyond textbook reformulations.
4. **Quantum dynamics & rule origin:** Everything here is classical; quantizing the constrained doublet and explaining *why* a constraint manifold like `|Ψ|² = 1` arises remain open.

*(See [`docs/v0.2_constraint_first_theory.md`](docs/v0.2_constraint_first_theory.md) §15 for the full boundary table and [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to tackle a v0.3 question.)*

---

## License & Citation

Released under the [MIT License](LICENSE). To cite this repository, use the GitHub *"Cite this repository"* button or [`CITATION.cff`](CITATION.cff).
