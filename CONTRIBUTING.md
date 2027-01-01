# Contributing & Research Standards

Contributions, replications, counterexamples, and **v0.3** experiments are warmly welcome.

## Guiding Epistemic Rules (§1 & §14)

Every contribution should preserve the discipline inherited from `docs/v0.1_constraint_first_theory_2026-10-16.md`:

1. **Tag claim levels explicitly (§1):** Separate *Ontological Hypotheses* (L1), *Modeling Axioms* (L2), *Mathematical Propositions* (L3), and *Empirical / Numerical Predictions* (L4).
2. **Avoid circularity & relabeling (§14):** Do not bake a desired force law or nonlinear potential into the unconstrained model and claim it "emerged." For example, Stage III evolves `(ψ₁, ψ₂)` directly in ℝ² with zero interaction term — never the reduced scalar Sine-Gordon angle `φ`.
3. **Report negative & surprising results honestly:** Both Stage I's conservation-vs.-healing trade-off and Stage II's out-of-band Tamm bound state came from honest inspection of discrepancies rather than hiding them.
4. **Zero-dependency simulations:** Keep core verification scripts inside `simulations/` pure Python 3.12 standard library so anyone can reproduce results with `python3 simulations/run_all.py`.

## Verification Checklist Before Opening a PR

```bash
# 1. Run all five stages and verify all 26/26 assertions pass
python3 simulations/run_all.py

# 2. Check that no machine-specific absolute paths were introduced
git grep -n "/home/" -- simulations/ docs/ web/ || echo "Clean!"
```

If you add a new stage or numerical test, include:
- A standalone script under `simulations/`,
- Quantitative pass/fail assertions wired into `simulations/run_all.py`,
- Plain-English explanation + outcome meaning *both if YES and if NO* (matching `web/intuitive_constraint_guide.html`).

## Open v0.3 Research Directions

1. **3+1D Derrick's Theorem Evasion:** Test `S²`/`S³` manifold constraints combined with Q-ball phase rotation, Skyrme/Faddeev-Hopf higher-derivative terms, or gauge fields.
2. **Long-Range `1/r²` Forces:** Investigate local (position-dependent) phase-equivalence constraints for massless mediators.
3. **Tabletop Lab Predictions:** Map open-door interference traps and constrained coupled arrays onto photonic waveguides or acoustic tubes to hunt for novel, un-fitted predictions.
4. **Quantum Extension:** Quantize the constrained free doublet (nonlinear sigma model) and test whether quantum fluctuations destroy or discretize the breather spectrum.
5. **Origin of the Constraint:** Model stiff radial relaxation vs. strict holonomic constraints and look for high-energy observables distinguishing them.

## Dual-Licensing Inbound Contribution Grant (Required for All PRs)

This repository is **dual-licensed** under GNU **`AGPL-3.0-or-later`** ([`LICENSE`](./LICENSE)) with a separate commercial/proprietary licensing option ([`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)). *(Commits prior to `v0.2.1` remain historically available under their original MIT terms.)*

By submitting a pull request, patch, or other contribution to this repository, you agree that:
1. Your contribution is your original work (or you have the legal right to submit it under these terms).
2. You grant **Alexdere** (`https://github.com/Alexdere`) a **perpetual, irrevocable, worldwide, non-exclusive, royalty-free, sublicensable license** to use, reproduce, modify, distribute, and sublicense your contribution under `AGPL-3.0-or-later`, a separate commercial license per [`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md), and any future open-source license selected by the maintainer (e.g., `MIT` or `Apache-2.0`).
3. You retain copyright to your own contribution (this is a non-exclusive inbound grant, not a copyright assignment).

