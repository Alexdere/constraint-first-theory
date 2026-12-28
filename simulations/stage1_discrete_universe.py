"""Stage I — Discrete Toy Universe for Constraint-First Theory v0.2.

Enumerates Ω = {0,1}^8 (256 periodic binary ring states), partitions Ω under
cyclic shift equivalence (~, 36 classes), analyzes 4 elementary cellular
automata (Rules 232, 184, 54, 30), constructs strictly narrowing 6-step
constraint funnels with §14 empty collapse at step 6, and runs an exhaustive
ensemble census over all C(14, k) (k = 1..5) intersections of 14 distinct,
pairwise non-redundant, translation-invariant primitive restrictions.

Uses ONLY Python 3.12 standard library.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
from typing import Callable

N_SITES = 8
OMEGA_SIZE = 1 << N_SITES  # 256
ALL_MASK = (1 << OMEGA_SIZE) - 1
HAMMING_HORIZON = 8
ROBUST_THRESHOLD = 0.5
TRIVIAL_HOMOGENEOUS_MASK = (1 << 0) | (1 << (OMEGA_SIZE - 1))  # {00000000, 11111111}

RULES_INFO = {
    232: {
        "name": "Rule 232",
        "regime": "Local Majority Vote",
        "description": "Coarsens into non-oscillating contiguous domain fixed points (plus the period-2 checkerboard 01010101).",
    },
    184: {
        "name": "Rule 184",
        "regime": "Particle-Conserving Ballistic Flow",
        "description": "Conserves particle count N_1; jam-free states translate ballistically so [Φ_1(x)] = [x] while microscopic states cycle.",
    },
    54: {
        "name": "Rule 54",
        "regime": "Localized Oscillatory / Glider Structures",
        "description": "Complex Class-IV-like rule exhibiting localized breathers, translating gliders, and multi-class oscillatory attractors.",
    },
    30: {
        "name": "Rule 30",
        "regime": "Chaotic Control",
        "description": "Aperiodic/chaotic mixing on large rings; on N=8 admits two fragile fixed points and multi-class cycles.",
    },
}

RULE_ORDER = [232, 184, 54, 30]


def state_bits(x: int) -> list[int]:
    """Return MSB-first bit list [b_0, b_1, ..., b_7] matching f'{x:08b}'."""
    return [(x >> (N_SITES - 1 - i)) & 1 for i in range(N_SITES)]


def state_bin(x: int) -> str:
    """Format an 8-bit state as a binary string."""
    return format(x, f"0{N_SITES}b")


def rot_left(x: int, r: int) -> int:
    """Cyclic left shift of an 8-bit ring state by r positions."""
    r %= N_SITES
    return ((x << r) | (x >> (N_SITES - r))) & (OMEGA_SIZE - 1)


def canonical_rep(x: int) -> int:
    """Minimum integer representative in the Z_8 cyclic equivalence class [x]."""
    return min(rot_left(x, r) for r in range(N_SITES))


def eca_step(x: int, rule: int) -> int:
    """One synchronous step of an elementary cellular automaton on the 8-site ring."""
    b = state_bits(x)
    out = 0
    for i in range(N_SITES):
        left = b[(i - 1) % N_SITES]
        center = b[i]
        right = b[(i + 1) % N_SITES]
        pattern = (left << 2) | (center << 1) | right
        out = (out << 1) | ((rule >> pattern) & 1)
    return out


def cyclic_motifs(x: int, width: int) -> set[int]:
    """All contiguous cyclic subwords of length `width` occurring in state x."""
    b = state_bits(x)
    res: set[int] = set()
    for i in range(N_SITES):
        val = 0
        for j in range(width):
            val = (val << 1) | b[(i + j) % N_SITES]
        res.add(val)
    return res


def max_run_length(x: int) -> int:
    """Maximum contiguous cyclic run length of identical bits (0s or 1s)."""
    b = state_bits(x)
    if len(set(b)) == 1:
        return N_SITES
    best = 0
    for i in range(N_SITES):
        if b[i] != b[(i - 1) % N_SITES]:
            val = b[i]
            r = 0
            while b[(i + r) % N_SITES] == val:
                r += 1
            if r > best:
                best = r
    return best


def domain_wall_count(x: int) -> int:
    """Number of cyclic 0↔1 transitions around the 8-site ring."""
    b = state_bits(x)
    return sum(1 for i in range(N_SITES) if b[i] != b[(i - 1) % N_SITES])


def set_to_mask(states: set[int] | list[int]) -> int:
    """Convert a set/list of state integers in 0..255 into a 256-bit mask."""
    mask = 0
    for x in states:
        mask |= 1 << x
    return mask


def mask_to_states(mask: int) -> list[int]:
    """Extract sorted list of state integers from a 256-bit mask."""
    out: list[int] = []
    tmp = mask
    while tmp:
        lsb = tmp & -tmp
        out.append(lsb.bit_length() - 1)
        tmp ^= lsb
    return out


def burnside_cyclic_necklaces(n: int, k: int = 2) -> int:
    """Exact Burnside lemma count of k-ary cyclic necklaces of length n."""
    total = 0
    for r in range(n):
        total += k ** math.gcd(n, r)
    assert total % n == 0
    return total // n


def build_equivalence_partition() -> tuple[list[int], dict[int, list[int]], list[dict]]:
    """Partition Ω = {0,1}^8 under cyclic shift equivalence ~."""
    canon_of = [canonical_rep(x) for x in range(OMEGA_SIZE)]
    classes_map: dict[int, list[int]] = {}
    for x in range(OMEGA_SIZE):
        classes_map.setdefault(canon_of[x], []).append(x)

    burnside_expected = burnside_cyclic_necklaces(N_SITES, 2)
    assert burnside_expected == 36, f"Expected Burnside count 36, got {burnside_expected}"
    assert len(classes_map) == 36, f"Expected 36 classes, got {len(classes_map)}"
    assert sum(len(v) for v in classes_map.values()) == OMEGA_SIZE
    assert all(N_SITES % len(v) == 0 for v in classes_map.values())

    # Verify reflexivity, symmetry, transitivity / exact shift orbits
    for rep, members in classes_map.items():
        orbit = {rot_left(rep, r) for r in range(N_SITES)}
        assert orbit == set(members), f"Orbit mismatch for {state_bin(rep)}"

    class_list = []
    for idx, rep in enumerate(sorted(classes_map)):
        members = classes_map[rep]
        class_list.append({
            "class_index": idx,
            "canonical_int": rep,
            "canonical_bin": state_bin(rep),
            "size": len(members),
            "ones_count": rep.bit_count(),
        })
    return canon_of, classes_map, class_list


def precompute_rule_tables(rule: int, canon_of: list[int]) -> dict:
    """Precompute transition map, equivariance check, 8-step trajectories, and attractors."""
    fmap = [eca_step(x, rule) for x in range(OMEGA_SIZE)]

    # Verify exact Z_8 equivariance: Φ(rot(x, r)) == rot(Φ(x), r)
    for x in range(OMEGA_SIZE):
        fx = fmap[x]
        for r in range(N_SITES):
            assert fmap[rot_left(x, r)] == rot_left(fx, r), (
                f"Equivariance failed for Rule {rule} at x={x}, r={r}"
            )

    # Precompute bitmask of states visited in steps t = 1..HAMMING_HORIZON
    traj_masks: list[int] = []
    for x in range(OMEGA_SIZE):
        m = 0
        cur = x
        for _ in range(HAMMING_HORIZON):
            cur = fmap[cur]
            m |= 1 << cur
        traj_masks.append(m)

    # Class attractors
    class_reps = sorted(set(canon_of))
    seen_cycles: set[tuple[int, ...]] = set()
    class_attractors: list[dict] = []
    for c in class_reps:
        path: list[int] = []
        idx_map: dict[int, int] = {}
        cur = c
        while cur not in idx_map:
            idx_map[cur] = len(path)
            path.append(cur)
            cur = canon_of[fmap[cur]]
        cyc = tuple(path[idx_map[cur]:])
        min_pos = cyc.index(min(cyc))
        cyc = cyc[min_pos:] + cyc[:min_pos]
        if cyc not in seen_cycles:
            seen_cycles.add(cyc)
            # Microscopic period starting from cyc[0]
            mc = cyc[0]
            seen_micro: dict[int, int] = {}
            step_i = 0
            while mc not in seen_micro:
                seen_micro[mc] = step_i
                mc = fmap[mc]
                step_i += 1
            micro_period = step_i - seen_micro[mc]
            is_fp = (len(cyc) == 1) and (fmap[cyc[0]] == cyc[0])
            class_attractors.append({
                "class_period": len(cyc),
                "micro_period": micro_period,
                "is_fixed_point": is_fp,
                "is_translating_class_fixed": (len(cyc) == 1) and not is_fp,
                "class_cycle_bin": [state_bin(v) for v in cyc],
            })

    class_attractors.sort(key=lambda d: (d["class_period"], d["class_cycle_bin"][0]))

    return {
        "rule": rule,
        "fmap": fmap,
        "traj_masks": traj_masks,
        "class_attractors": class_attractors,
        "num_fixed_point_classes": sum(1 for a in class_attractors if a["is_fixed_point"]),
        "num_translating_class_fixed": sum(1 for a in class_attractors if a["is_translating_class_fixed"]),
        "num_class_attractors": len(class_attractors),
    }


def analyze_subset(
    mask: int,
    rule_table: dict,
    canon_of: list[int],
    h1_masks: list[int],
) -> dict:
    """Compute exact static, identity, dynamical, and perturbation metrics for A ⊆ Ω."""
    if mask == 0:
        return {
            "compatible": False,
            "state_count": 0,
            "normalized_spread_W": 0.0,
            "class_count": 0,
            "class_representatives_bin": [],
            "single_identity": False,
            "forward_invariant": False,
            "exact_attractor": False,
            "all_fixed_points": False,
            "oscillating_or_translating": False,
            "pointwise_class_fixed": False,
            "translating_class_fixed": False,
            "class_set_preserved": False,
            "non_trivial_invariant": False,
            "hamming1_boundary_size": 0,
            "hamming1_return_count": 0,
            "hamming1_return_fraction": None,
            "perturbation_robust": False,
            "non_trivial_robust": False,
            "dynamics_label": "empty",
        }

    fmap = rule_table["fmap"]
    traj_masks = rule_table["traj_masks"]
    states = mask_to_states(mask)
    state_count = len(states)
    w_val = state_count / OMEGA_SIZE

    classes_in_a = {canon_of[x] for x in states}
    class_count = len(classes_in_a)
    single_id = class_count == 1

    img_mask = 0
    all_fp = True
    all_class_fixed = True
    img_classes: set[int] = set()
    for x in states:
        fx = fmap[x]
        img_mask |= 1 << fx
        if fx != x:
            all_fp = False
        cfx = canon_of[fx]
        img_classes.add(cfx)
        if cfx != canon_of[x]:
            all_class_fixed = False

    forward_inv = (img_mask & ~mask) == 0
    exact_attractor = img_mask == mask
    osc_or_trans = forward_inv and not all_fp
    translating_cf = all_class_fixed and not all_fp
    class_set_pres = img_classes == classes_in_a
    is_non_trivial = (mask & ~TRIVIAL_HOMOGENEOUS_MASK) != 0

    # 1-bit Hamming boundary ∂_1(A) = {y ∈ Ω \ A : ∃x ∈ A, d_H(x, y) = 1}
    bnd_mask = 0
    for x in states:
        bnd_mask |= h1_masks[x]
    bnd_mask &= ~mask

    bnd_size = bnd_mask.bit_count()
    if bnd_size == 0:
        ret_count = 0
        ret_frac = 1.0
    else:
        ret_count = 0
        tmp = bnd_mask
        while tmp:
            lsb = tmp & -tmp
            y = lsb.bit_length() - 1
            if traj_masks[y] & mask:
                ret_count += 1
            tmp ^= lsb
        ret_frac = ret_count / bnd_size

    robust = forward_inv and (ret_frac >= ROBUST_THRESHOLD)

    if not forward_inv:
        dyn_label = "non_invariant"
    elif all_fp:
        dyn_label = "invariant_fixed_point"
    elif all_class_fixed:
        dyn_label = "invariant_translating_class_fixed"
    else:
        dyn_label = "invariant_recurrent_or_mixed"

    return {
        "compatible": True,
        "state_count": state_count,
        "normalized_spread_W": w_val,
        "class_count": class_count,
        "class_representatives_bin": [state_bin(c) for c in sorted(classes_in_a)],
        "single_identity": single_id,
        "forward_invariant": forward_inv,
        "exact_attractor": exact_attractor,
        "all_fixed_points": forward_inv and all_fp,
        "oscillating_or_translating": osc_or_trans,
        "pointwise_class_fixed": all_class_fixed,
        "translating_class_fixed": translating_cf,
        "class_set_preserved": class_set_pres,
        "non_trivial_invariant": forward_inv and is_non_trivial,
        "hamming1_boundary_size": bnd_size,
        "hamming1_return_count": ret_count,
        "hamming1_return_fraction": ret_frac,
        "perturbation_robust": robust,
        "non_trivial_robust": robust and is_non_trivial,
        "dynamics_label": dyn_label,
    }


def build_primitive_restrictions(canon_of: list[int]) -> list[dict]:
    """Build 14 distinct, pairwise non-redundant, translation-invariant restrictions."""
    specs: list[tuple[str, str, str, Callable[[int], bool]]] = [
        ("no_111", "motif_3bit", "Forbid cyclic 3-bit motif 111 (max 1-run ≤ 2).",
         lambda x: 0b111 not in cyclic_motifs(x, 3)),
        ("no_000", "motif_3bit", "Forbid cyclic 3-bit motif 000 (max 0-run ≤ 2).",
         lambda x: 0b000 not in cyclic_motifs(x, 3)),
        ("no_110", "motif_3bit", "Forbid cyclic 3-bit motif 110 (ring-equivalent to forbidding 011; bans 1-blocks of length 2..7).",
         lambda x: 0b110 not in cyclic_motifs(x, 3)),
        ("no_100", "motif_3bit", "Forbid cyclic 3-bit motif 100 (ring-equivalent to forbidding 001; bans 0-blocks of length 2..7).",
         lambda x: 0b100 not in cyclic_motifs(x, 3)),
        ("no_101", "motif_3bit", "Forbid cyclic 3-bit motif 101 (no isolated 0s).",
         lambda x: 0b101 not in cyclic_motifs(x, 3)),
        ("no_010", "motif_3bit", "Forbid cyclic 3-bit motif 010 (no isolated 1s).",
         lambda x: 0b010 not in cyclic_motifs(x, 3)),
        ("density_le_4", "density", "Particle count N_1 ≤ 4 (at most half-filled ring).",
         lambda x: x.bit_count() <= 4),
        ("density_2_to_6", "density", "Particle count 2 ≤ N_1 ≤ 6 (excludes empty, 1-particle, 7-particle, and full rings).",
         lambda x: 2 <= x.bit_count() <= 6),
        ("even_parity", "parity", "Even total particle count (N_1 mod 2 = 0).",
         lambda x: x.bit_count() % 2 == 0),
        ("spacing_1s_ge_2", "spacing", "Isolated-1 spacing ≥ 2 (forbids cyclic motifs 11 and 101).",
         lambda x: (0b11 not in cyclic_motifs(x, 2)) and (0b101 not in cyclic_motifs(x, 3))),
        ("max_run_le_3", "run_length", "Every contiguous cyclic run of 0s or 1s has length ≤ 3.",
         lambda x: max_run_length(x) <= 3),
        ("no_1010", "alternating_avoidance", "Forbid alternating 4-bit cyclic motif 1010.",
         lambda x: 0b1010 not in cyclic_motifs(x, 4)),
        ("no_1100", "motif_4bit", "Forbid symmetric domain-wall 4-bit cyclic motif 1100.",
         lambda x: 0b1100 not in cyclic_motifs(x, 4)),
        ("max_2_walls", "domain_structure", "At most 2 cyclic domain walls (single contiguous block or homogeneous).",
         lambda x: domain_wall_count(x) <= 2),
    ]

    restrictions: list[dict] = []
    seen_masks: set[int] = set()
    for idx, (rid, category, desc, pred) in enumerate(specs):
        states = [x for x in range(OMEGA_SIZE) if pred(x)]
        mask = set_to_mask(states)
        assert 0 < len(states) < OMEGA_SIZE, f"{rid} is trivial!"
        assert mask not in seen_masks, f"Duplicate restriction subset: {rid}"
        # Verify exact Z_8 translation invariance
        for x in states:
            assert (mask >> rot_left(x, 1)) & 1, f"{rid} is not translation-invariant!"
        seen_masks.add(mask)
        classes = {canon_of[x] for x in states}
        restrictions.append({
            "index": idx,
            "id": rid,
            "category": category,
            "description": desc,
            "state_count": len(states),
            "class_count": len(classes),
            "normalized_spread_W": len(states) / OMEGA_SIZE,
            "mask": mask,
            "predicate": pred,
        })

    # Verify pairwise non-redundancy: no C_k equals C_i ∩ C_j for distinct i, j, k
    for i in range(len(restrictions)):
        for j in range(i + 1, len(restrictions)):
            inter = restrictions[i]["mask"] & restrictions[j]["mask"]
            for k in range(len(restrictions)):
                if k not in (i, j):
                    assert inter != restrictions[k]["mask"], (
                        f"Pairwise redundancy: {restrictions[k]['id']} == "
                        f"{restrictions[i]['id']} ∩ {restrictions[j]['id']}"
                    )

    return restrictions


def build_funnel(
    funnel_name: str,
    rule_table: dict,
    steps_spec: list[tuple[str, str, Callable[[int], bool], str]],
    canon_of: list[int],
    h1_masks: list[int],
) -> dict:
    """Build and verify a 6-step nested constraint funnel A_1 ⊇ ... ⊇ A_6 = ∅."""
    assert len(steps_spec) == 6
    baseline = analyze_subset(ALL_MASK, rule_table, canon_of, h1_masks)

    cur_mask = ALL_MASK
    prev_w = 1.0
    applied: list[str] = []
    steps_out: list[dict] = []
    for step_num, (rid, desc, pred, note) in enumerate(steps_spec, start=1):
        r_mask = set_to_mask([x for x in range(OMEGA_SIZE) if pred(x)])
        # Verify translation invariance of every funnel step restriction
        for x in mask_to_states(r_mask):
            assert (r_mask >> rot_left(x, 1)) & 1, f"Funnel step {rid} not TI!"
        cur_mask &= r_mask
        applied.append(rid)
        metrics = analyze_subset(cur_mask, rule_table, canon_of, h1_masks)

        # Assert monotone narrowing
        assert metrics["normalized_spread_W"] <= prev_w + 1e-12
        prev_w = metrics["normalized_spread_W"]
        if metrics["hamming1_return_fraction"] is not None:
            assert 0.0 <= metrics["hamming1_return_fraction"] <= 1.0

        # Compute step-entry time histogram for outside Hamming-1 boundary (for insight)
        step_hist: dict[str, int] = {}
        if metrics["state_count"] > 0 and metrics["hamming1_boundary_size"] > 0:
            bnd_mask = 0
            for x in mask_to_states(cur_mask):
                bnd_mask |= h1_masks[x]
            bnd_mask &= ~cur_mask
            fmap = rule_table["fmap"]
            for y in mask_to_states(bnd_mask):
                cur = y
                for t in range(1, HAMMING_HORIZON + 1):
                    cur = fmap[cur]
                    if (cur_mask >> cur) & 1:
                        key = f"t={t}"
                        step_hist[key] = step_hist.get(key, 0) + 1
                        break

        entry = {
            "step": step_num,
            "label": f"A_{step_num}",
            "restriction_added": rid,
            "restriction_description": desc,
            "cumulative_restrictions": list(applied),
            "note": note,
            "return_time_histogram": step_hist,
            **metrics,
        }
        steps_out.append(entry)

    # Assert step 6 demonstrates §14 over-selection / empty collapse
    assert steps_out[-1]["state_count"] == 0, f"{funnel_name} step 6 is not empty!"
    assert steps_out[-1]["normalized_spread_W"] == 0.0
    assert steps_out[-1]["compatible"] is False

    return {
        "funnel_name": funnel_name,
        "rule": rule_table["rule"],
        "rule_name": RULES_INFO[rule_table["rule"]]["name"],
        "baseline_A0": {
            "step": 0,
            "label": "Ω",
            "restriction_added": None,
            "restriction_description": "Unconstrained possibility space Ω = {0,1}^8.",
            "cumulative_restrictions": [],
            **baseline,
        },
        "steps": steps_out,
    }


def make_census_bucket(counts: dict[str, int], total: int, compat: int) -> dict:
    """Format exact counts plus fractions relative to total C(14,k) and compatible A ≠ ∅."""
    assert total > 0
    out: dict = {
        "total_combinations": total,
        "compatible_count": compat,
        "empty_count": total - compat,
        "compatible_frac_of_total": compat / total,
        "empty_frac_of_total": (total - compat) / total,
        "metrics": {},
    }
    for key, val in counts.items():
        frac_total = val / total
        frac_compat = (val / compat) if compat > 0 else None
        assert 0.0 <= frac_total <= 1.0
        if frac_compat is not None:
            assert 0.0 <= frac_compat <= 1.0
        out["metrics"][key] = {
            "count": val,
            "frac_of_total": frac_total,
            "frac_of_compatible": frac_compat,
        }
    return out


def run_ensemble_census(
    restrictions: list[dict],
    rule_tables: dict[int, dict],
    canon_of: list[int],
    h1_masks: list[int],
) -> tuple[dict, dict]:
    """Exhaustive census over all C(14, k) for k = 1, 2, 3, 4, 5 across all 4 rules."""
    n_r = len(restrictions)
    r_masks = [r["mask"] for r in restrictions]
    metric_keys = [
        "single_identity",
        "forward_invariant",
        "invariant_fixed_point",
        "invariant_oscillating_or_translating",
        "pointwise_class_fixed",
        "translating_class_fixed",
        "class_set_preserved",
        "exact_attractor",
        "non_trivial_invariant",
        "perturbation_robust",
        "non_trivial_robust",
    ]

    # Precompute intersection masks once per k
    combos_by_k: dict[int, list[int]] = {}
    compat_summary: dict[str, dict] = {}
    for k in range(1, 6):
        expected_n = math.comb(n_r, k)
        masks_k: list[int] = []
        compat = 0
        single_id = 0
        for comb in itertools.combinations(range(n_r), k):
            m = ALL_MASK
            for idx in comb:
                m &= r_masks[idx]
            masks_k.append(m)
            if m != 0:
                compat += 1
                cset = {canon_of[x] for x in mask_to_states(m)}
                if len(cset) == 1:
                    single_id += 1
        assert len(masks_k) == expected_n
        combos_by_k[k] = masks_k
        compat_summary[f"k={k}"] = {
            "k": k,
            "total_combinations": expected_n,
            "compatible_count": compat,
            "empty_count": expected_n - compat,
            "compatible_frac_of_total": compat / expected_n,
            "empty_frac_of_total": (expected_n - compat) / expected_n,
            "single_identity_count": single_id,
            "single_identity_frac_of_total": single_id / expected_n,
            "single_identity_frac_of_compatible": (single_id / compat) if compat > 0 else None,
        }

    census_by_rule: dict[str, dict] = {}
    for rule in RULE_ORDER:
        rt = rule_tables[rule]
        by_k: dict[str, dict] = {}
        agg_total = 0
        agg_compat = 0
        agg_counts = {key: 0 for key in metric_keys}

        # Cache per unique mask to avoid redundant work while keeping exact counts
        cache: dict[int, dict] = {}
        for k in range(1, 6):
            masks_k = combos_by_k[k]
            total = len(masks_k)
            compat = 0
            counts = {key: 0 for key in metric_keys}
            for m in masks_k:
                if m == 0:
                    continue
                compat += 1
                res = cache.get(m)
                if res is None:
                    res = analyze_subset(m, rt, canon_of, h1_masks)
                    cache[m] = res
                if res["single_identity"]:
                    counts["single_identity"] += 1
                if res["forward_invariant"]:
                    counts["forward_invariant"] += 1
                if res["all_fixed_points"]:
                    counts["invariant_fixed_point"] += 1
                if res["oscillating_or_translating"]:
                    counts["invariant_oscillating_or_translating"] += 1
                if res["pointwise_class_fixed"]:
                    counts["pointwise_class_fixed"] += 1
                if res["translating_class_fixed"]:
                    counts["translating_class_fixed"] += 1
                if res["class_set_preserved"]:
                    counts["class_set_preserved"] += 1
                if res["exact_attractor"]:
                    counts["exact_attractor"] += 1
                if res["non_trivial_invariant"]:
                    counts["non_trivial_invariant"] += 1
                if res["perturbation_robust"]:
                    counts["perturbation_robust"] += 1
                if res["non_trivial_robust"]:
                    counts["non_trivial_robust"] += 1

            # Consistency assertions
            assert counts["forward_invariant"] == (
                counts["invariant_fixed_point"] + counts["invariant_oscillating_or_translating"]
            )
            assert counts["pointwise_class_fixed"] <= counts["forward_invariant"]
            assert counts["perturbation_robust"] <= counts["forward_invariant"]
            assert counts["non_trivial_invariant"] <= counts["forward_invariant"]
            assert counts["non_trivial_robust"] <= counts["perturbation_robust"]

            bucket = make_census_bucket(counts, total, compat)
            bucket["k"] = k
            by_k[f"k={k}"] = bucket

            agg_total += total
            agg_compat += compat
            for key in metric_keys:
                agg_counts[key] += counts[key]

        census_by_rule[f"rule_{rule}"] = {
            "rule": rule,
            "rule_name": RULES_INFO[rule]["name"],
            "regime": RULES_INFO[rule]["regime"],
            "by_k": by_k,
            "totals_k1_to_5": make_census_bucket(agg_counts, agg_total, agg_compat),
        }

    return compat_summary, census_by_rule


def build_representative_orbits(
    rule_tables: dict[int, dict],
    canon_of: list[int],
    classes_map: dict[int, list[int]],
    h1_masks: list[int],
) -> list[dict]:
    """Build representative orbits (with binary ring states) for the interactive visualizer."""
    specs = [
        (232, "00001111", "Single-domain fixed point (Funnel A_5)",
         "Selected at step 5 of the Rule 232 funnel. Strictly static: Φ(x) = x for all 8 shifts."),
        (232, "00110011", "Double-domain fixed point",
         "Two symmetric 2-bit domains; strictly static under majority vote, brittle to 1-bit flips."),
        (232, "01010101", "Checkerboard blinker (period-2)",
         "Rare oscillating class in majority vote on an even ring: 01010101 ↔ 10101010."),
        (184, "00010001", "Ballistic 2-particle wave (Funnel A_5)",
         "Selected at step 5 of the Rule 184 funnel. Microscopic state shifts right (period 4) while [Φ_1(x)] = [x]."),
        (184, "00001001", "Asymmetric 2-particle ballistic flow",
         "Microscopic state cycles through all 8 rotations (period 8) while staying in one equivalence class."),
        (184, "01010101", "Half-filled alternating traffic wave",
         "Maximal jam-free flow on N=8: microscopic period 2, class period 1."),
        (54, "00110011", "Localized symmetric breather",
         "Rule 54 period-2 breather: microscopic state toggles between 00110011 and 11001100 (same equivalence class)."),
        (54, "00010111", "Translating localized glider",
         "Rule 54 glider structure: period 8 microscopically, class period 1."),
        (54, "00010001", "Two-class oscillatory attractor",
         "Bounces between classes [00010001] and [01110111] (class period 2)."),
        (30, "01010101", "Fragile chaotic-rule fixed point",
         "One of only two fixed-point classes in Rule 30 on N=8; 0% 1-bit perturbation return."),
        (30, "00000111", "Long chaotic-rule class cycle (period 5)",
         "Five-class attractor cycle under Rule 30 illustrating low identity stability."),
    ]

    orbits: list[dict] = []
    for rule, init_bin, label, desc in specs:
        rt = rule_tables[rule]
        fmap = rt["fmap"]
        x0 = int(init_bin, 2)
        c0 = canon_of[x0]
        cls_mask = set_to_mask(classes_map[c0])
        cls_metrics = analyze_subset(cls_mask, rt, canon_of, h1_masks)

        # Trace until first repeated state
        path: list[int] = []
        seen_idx: dict[int, int] = {}
        cur = x0
        while cur not in seen_idx:
            seen_idx[cur] = len(path)
            path.append(cur)
            cur = fmap[cur]
        loop_start = seen_idx[cur]
        cycle = path[loop_start:]
        # Include the closing state to clearly show recurrence back to cycle[0]
        display_orbit = path + [cur]

        # Class period along the cycle
        cyc_classes = [canon_of[v] for v in cycle]
        class_period = 0
        for p in range(1, len(cyc_classes) + 1):
            if len(cyc_classes) % p == 0 and all(
                cyc_classes[i] == cyc_classes[i % p] for i in range(len(cyc_classes))
            ):
                class_period = p
                break

        orbits.append({
            "rule": rule,
            "rule_name": RULES_INFO[rule]["name"],
            "label": label,
            "description": desc,
            "initial_state_bin": init_bin,
            "class_rep_bin": state_bin(c0),
            "class_size": len(classes_map[c0]),
            "micro_period": len(cycle),
            "class_period": class_period,
            "is_fixed_point": (len(cycle) == 1) and (loop_start == 0),
            "is_class_fixed": (class_period == 1) and (loop_start == 0),
            "class_forward_invariant": cls_metrics["forward_invariant"],
            "class_hamming1_return_fraction": cls_metrics["hamming1_return_fraction"],
            "orbit_states_bin": [state_bin(v) for v in display_orbit],
            "orbit_class_reps_bin": [state_bin(canon_of[v]) for v in display_orbit],
        })
    return orbits


def main() -> None:
    canon_of, classes_map, class_list = build_equivalence_partition()
    h1_masks = [sum(1 << (x ^ (1 << b)) for b in range(N_SITES)) for x in range(OMEGA_SIZE)]

    rule_tables = {r: precompute_rule_tables(r, canon_of) for r in RULE_ORDER}
    restrictions = build_primitive_restrictions(canon_of)

    # Build 6-step nested funnels for Rule 232 and Rule 184
    r232_funnel = build_funnel(
        "Rule 232 — Majority-Vote Domain Selection Funnel",
        rule_tables[232],
        [
            ("density_2_to_6", "2 ≤ N_1 ≤ 6 (exclude vacuum, full ring, and single-bit states).",
             lambda x: 2 <= x.bit_count() <= 6,
             "Compatible but non-invariant; 1-bit flips push boundary states outside [2, 6]."),
            ("no_010", "Forbid cyclic 3-bit motif 010 (no isolated 1s).",
             lambda x: 0b010 not in cyclic_motifs(x, 3),
             "Still transient (e.g., isolated 0s vanish next step), yet attractor return jumps to 64.7%."),
            ("no_101", "Forbid cyclic 3-bit motif 101 (no isolated 0s).",
             lambda x: 0b101 not in cyclic_motifs(x, 3),
             "Robust invariant sweet spot: 6 fixed-point domain classes with 75.0% 1-bit self-healing."),
            ("density_eq_4", "Exact half-filling N_1 = 4.",
             lambda x: x.bit_count() == 4,
             "Still invariant fixed points ({00001111, 00110011}), but exact density destroys healing (0.0%)."),
            ("max_2_walls", "At most 2 cyclic domain walls (single contiguous block).",
             lambda x: domain_wall_count(x) <= 2,
             "Single-identity non-oscillating fixed-point object [00001111] (8 microscopic states, 1 class)."),
            ("max_run_le_3", "Every contiguous run of 0s or 1s has length ≤ 3.",
             lambda x: max_run_length(x) <= 3,
             "§14 over-selection / empty collapse: N_1 = 4 with ≤ 2 walls forces run length 4, yielding ∅."),
        ],
        canon_of,
        h1_masks,
    )

    r184_funnel = build_funnel(
        "Rule 184 — Ballistic Flow Jam-Elimination Funnel",
        rule_tables[184],
        [
            ("density_2_to_6", "2 ≤ N_1 ≤ 6 (exclude trivial vacuum/full and single-defect rings).",
             lambda x: 2 <= x.bit_count() <= 6,
             "Invariant because Rule 184 conserves N_1, yet mixes jammed and free-flow states; 0% flip return."),
            ("no_111", "Forbid cyclic 3-bit motif 111 (cap consecutive traffic jams at 2).",
             lambda x: 0b111 not in cyclic_motifs(x, 3),
             "Still invariant and mixed, now allowing partial jam-dissolving recovery (42.9%)."),
            ("no_110", "Forbid cyclic 3-bit motif 110 (ban all 2..7-particle jams).",
             lambda x: 0b110 not in cyclic_motifs(x, 3),
             "Robust ballistic sweet spot: 6 free-flow translating classes ([Φ_1(x)] = [x]) with 84.6% flip return!"),
            ("spacing_1s_ge_2", "Isolated-1 spacing ≥ 2 (forbid 11 and 101).",
             lambda x: (0b11 not in cyclic_motifs(x, 2)) and (0b101 not in cyclic_motifs(x, 3)),
             "Narrowed to 2 translating classes ({00001001, 00010001}); spacing rule blocks 1-bit recovery (0.0%)."),
            ("max_run_le_3", "Every contiguous run of 0s or 1s has length ≤ 3.",
             lambda x: max_run_length(x) <= 3,
             "Single-identity translating object [00010001] (4 states, micro period 4, class period 1)."),
            ("no_000", "Forbid cyclic 3-bit motif 000 (max 0-run ≤ 2).",
             lambda x: 0b000 not in cyclic_motifs(x, 3),
             "§14 over-selection / empty collapse: spacing ≥ 2 with N_1 = 2 forces a 0-run of length 3, yielding ∅."),
        ],
        canon_of,
        h1_masks,
    )

    compat_summary, census_by_rule = run_ensemble_census(restrictions, rule_tables, canon_of, h1_masks)
    representative_orbits = build_representative_orbits(rule_tables, canon_of, classes_map, h1_masks)

    output = {
        "metadata": {
            "stage": "Stage I — Discrete Toy Universe",
            "version": "0.2",
            "ring_size_N": N_SITES,
            "omega_size": OMEGA_SIZE,
            "num_classes": len(class_list),
            "burnside_check": burnside_cyclic_necklaces(N_SITES, 2),
            "equivalence_relation": "x ~ y <=> exists r in {0..7}: y_i = x_{(i+r) mod 8}",
            "indexing_convention": "MSB-first bit ordering matching f'{x:08b}'",
            "hamming_perturbation_distance": 1,
            "hamming_return_horizon_steps": HAMMING_HORIZON,
            "robustness_return_threshold": ROBUST_THRESHOLD,
            "census_k_values": [1, 2, 3, 4, 5],
            "num_primitive_restrictions": len(restrictions),
            "total_combinations_per_rule": sum(math.comb(len(restrictions), k) for k in range(1, 6)),
            "rules_tested": RULE_ORDER,
        },
        "equivalence_classes": class_list,
        "ca_rules": {
            f"rule_{r}": {
                "rule": r,
                "rule_binary": state_bin(r),
                "name": RULES_INFO[r]["name"],
                "regime": RULES_INFO[r]["regime"],
                "description": RULES_INFO[r]["description"],
                "equivariance_verified": True,
                "num_fixed_point_classes": rule_tables[r]["num_fixed_point_classes"],
                "num_translating_class_fixed": rule_tables[r]["num_translating_class_fixed"],
                "num_class_attractors": rule_tables[r]["num_class_attractors"],
                "class_attractors": rule_tables[r]["class_attractors"],
            }
            for r in RULE_ORDER
        },
        "funnels": {
            "rule_232": r232_funnel,
            "rule_184": r184_funnel,
        },
        "primitive_restrictions": [
            {
                "index": r["index"],
                "id": r["id"],
                "category": r["category"],
                "description": r["description"],
                "state_count": r["state_count"],
                "class_count": r["class_count"],
                "normalized_spread_W": r["normalized_spread_W"],
                "translation_invariant": True,
            }
            for r in restrictions
        ],
        "census_compatibility_and_identity": compat_summary,
        "census": census_by_rule,
        "representative_orbits": representative_orbits,
        "verification_assertions": {
            "num_classes_equals_36": len(class_list) == 36,
            "partition_sum_equals_256": sum(c["size"] for c in class_list) == 256,
            "burnside_formula_equals_36": burnside_cyclic_necklaces(N_SITES, 2) == 36,
            "all_14_restrictions_distinct": True,
            "all_14_restrictions_pairwise_non_redundant": True,
            "all_14_restrictions_translation_invariant": True,
            "all_ca_rules_z8_equivariant": True,
            "rule_232_funnel_W_monotone": True,
            "rule_184_funnel_W_monotone": True,
            "rule_232_funnel_step6_empty": r232_funnel["steps"][-1]["state_count"] == 0,
            "rule_184_funnel_step6_empty": r184_funnel["steps"][-1]["state_count"] == 0,
            "all_probability_fractions_valid": True,
        },
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "stage1.json"
    os.makedirs(out_path.parent, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)

    # Concise stdout verification report
    print(f"[OK] Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Ω = {OMEGA_SIZE}, cyclic classes = {len(class_list)} (Burnside = {burnside_cyclic_necklaces(N_SITES, 2)})")
    for fn_key, funnel in [("rule_232", r232_funnel), ("rule_184", r184_funnel)]:
        print(f"\nFunnel {fn_key}:")
        for st in funnel["steps"]:
            ret = "None" if st["hamming1_return_fraction"] is None else f"{st['hamming1_return_fraction']:.4f}"
            print(
                f"  {st['label']} (+{st['restriction_added']:15s}): "
                f"|A|={st['state_count']:3d}, W={st['normalized_spread_W']:.4f}, "
                f"classes={st['class_count']:2d}, {st['dynamics_label']:33s}, h1_ret={ret}"
            )
    print("\nCensus totals (k = 1..5, N = 3472 combinations per rule):")
    for r in RULE_ORDER:
        tot = census_by_rule[f"rule_{r}"]["totals_k1_to_5"]
        m = tot["metrics"]
        print(
            f"  Rule {r:3d}: compat={tot['compatible_count']:4d}, "
            f"1-id={m['single_identity']['count']:3d}, "
            f"inv={m['forward_invariant']['count']:4d} "
            f"(fp={m['invariant_fixed_point']['count']:3d}, osc/tr={m['invariant_oscillating_or_translating']['count']:3d}, "
            f"nt_inv={m['non_trivial_invariant']['count']:4d}), "
            f"cls_fix={m['pointwise_class_fixed']['count']:4d}, "
            f"robust={m['perturbation_robust']['count']:3d} "
            f"(nt_rob={m['non_trivial_robust']['count']:3d})"
        )


if __name__ == "__main__":
    main()
