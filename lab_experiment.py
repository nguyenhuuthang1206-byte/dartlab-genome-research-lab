"""Deterministic 6-engine computational research investigation on DartLab Genome v0.1.0-preview.

Standard-library Python 3.12 only. Zero external packages. Zero network calls. Fixed seed 42.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from adapters import GraphIR, propagate_mm1_interval, run_envelope


def load_engines(engine_dir: Path) -> Dict[str, Any]:
    sys.path.insert(0, str(engine_dir.resolve()))
    import causal
    import connectivity
    import push_sum
    import queue_mm1
    import ramsey
    import regret_matching

    return {
        "ramsey": ramsey.ramsey,
        "connectivity": connectivity.graph,
        "push_sum": push_sum.push_sum,
        "queue_mm1": queue_mm1.queue,
        "regret_matching": regret_matching.regret,
        "causal_estimate": causal.estimate,
        "causal_identify": causal.identify,
    }


def experiment_1_ramsey_connectivity(eng: Dict[str, Any]) -> Dict[str, Any]:
    """Combine ramsey.py extremal witnesses with connectivity.py node-failure sweeps."""
    t0 = time.perf_counter()
    r5 = eng["ramsey"]({"nodes": 5})
    r6 = eng["ramsey"]({"nodes": 6})
    ramsey_c5 = GraphIR.from_ramsey(5, r5)
    complete_k5 = GraphIR(
        nodes=5,
        undirected_edges=tuple((i, j) for i in range(5) for j in range(i + 1, 5)),
    )
    ring_c10 = GraphIR(
        nodes=10,
        undirected_edges=tuple((i, (i + 1) % 10) for i in range(10)),
    )

    def sweep_removals(g: GraphIR, k: int) -> Dict[str, Any]:
        combos = list(itertools.combinations(range(g.nodes), k))
        disconnected = 0
        min_lcf = 1.0
        sum_lcf = 0.0
        for rem in combos:
            res = eng["connectivity"](g.to_connectivity(removed=list(rem)))
            lcf = res["largest_component_fraction_original"]
            if len(res["component_sizes"]) > 1:
                disconnected += 1
            min_lcf = min(min_lcf, lcf)
            sum_lcf += lcf
        return {
            "k_removed": k,
            "cases": len(combos),
            "disconnected_cases": disconnected,
            "disconnect_rate": round(disconnected / len(combos), 4),
            "mean_largest_component_frac": round(sum_lcf / len(combos), 4),
            "min_largest_component_frac": round(min_lcf, 4),
        }

    out = {
        "ramsey_n5": {
            "status": r5["status"],
            "edge_count": len(r5["red_edges"]),
            "red_edges": r5["red_edges"],
            "colourings_examined": r5["colourings_examined"],
        },
        "ramsey_n6": {
            "status": r6["status"],
            "colourings_examined": r6["colourings_examined"],
            "formal_kernel_verified": r6["formal_kernel_verified"],
        },
        "fragility_sweeps": {
            "ramsey_c5_k1": sweep_removals(ramsey_c5, 1),
            "ramsey_c5_k2": sweep_removals(ramsey_c5, 2),
            "complete_k5_k2": sweep_removals(complete_k5, 2),
            "ring_c10_k2": sweep_removals(ring_c10, 2),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    return out


def experiment_2_heavy_traffic_amplification(eng: Dict[str, Any]) -> Dict[str, Any]:
    """Propagate push_sum consensus residuals into M/M/1 queueing near rho -> 1."""
    t0 = time.perf_counter()
    r5 = eng["ramsey"]({"nodes": 5})
    c5 = GraphIR.from_ramsey(5, r5)
    c5_edges = c5.to_push_sum_edges()

    service_rate = 10.0
    rhos = [0.50, 0.75, 0.85, 0.92, 0.96, 0.985]
    steps_grid = [2, 5, 10, 20, 50]
    rows: List[Dict[str, Any]] = []

    for rho in rhos:
        true_lambda = rho * service_rate
        # Asymmetric local traffic across the 5 nodes summing to 5 * true_lambda
        offsets = [0.35, -0.25, 0.20, -0.18, -0.12]
        initial = [round(true_lambda * (1.0 + o), 6) for o in offsets]
        true_q = eng["queue_mm1"]({"arrival_rate": true_lambda, "service_rate": service_rate})
        true_wq = true_q["mean_wait_queue"]

        for steps in steps_grid:
            ps = eng["push_sum"]({"initial": initial, "edges": c5_edges, "steps": steps})
            # Check both max overshoot node (triggers false instability) and min undershoot node
            est_max = max(ps["estimates"])
            est_worst = max(ps["estimates"], key=lambda v: abs(v - ps["initial_mean"]))
            cons_rel_err = abs(est_worst - true_lambda) / true_lambda
            est_q = eng["queue_mm1"]({"arrival_rate": est_worst, "service_rate": service_rate})
            max_q = eng["queue_mm1"]({"arrival_rate": est_max, "service_rate": service_rate})
            interval = propagate_mm1_interval(
                eng["queue_mm1"],
                arrival_est=ps["initial_mean"],
                error_radius=ps["max_error"],
                service_rate=service_rate,
            )

            stability_flip = (not est_q["stable"]) or (not max_q["stable"])
            if not est_q["stable"]:
                wq_rel_err = None
                amp_factor = None
            else:
                wq_rel_err = abs(est_q["mean_wait_queue"] - true_wq) / true_wq
                amp_factor = (wq_rel_err / cons_rel_err) if cons_rel_err > 1e-12 else 0.0

            rows.append(
                {
                    "rho": rho,
                    "steps": steps,
                    "true_lambda": round(true_lambda, 4),
                    "worst_est_lambda": round(est_worst, 6),
                    "max_est_lambda": round(est_max, 6),
                    "consensus_rel_err_pct": round(cons_rel_err * 100.0, 4),
                    "true_wait_queue": round(true_wq, 4),
                    "est_wait_queue": None if not est_q["stable"] else round(est_q["mean_wait_queue"], 4),
                    "wait_rel_err_pct": None if wq_rel_err is None else round(wq_rel_err * 100.0, 2),
                    "amplification_factor": None if amp_factor is None else round(amp_factor, 2),
                    "stability_flip": stability_flip,
                    "interval_ambiguous": interval["stability_ambiguous"],
                }
            )

    flips = sum(1 for r in rows if r["stability_flip"])
    ambiguous = sum(1 for r in rows if r["interval_ambiguous"])
    finite_amps = [r["amplification_factor"] for r in rows if r["amplification_factor"] is not None]
    return {
        "topology": "Ramsey C5 (5 nodes, 10 directed edges)",
        "service_rate": service_rate,
        "total_conditions": len(rows),
        "stability_flips": flips,
        "interval_ambiguous_cases": ambiguous,
        "max_amplification_factor": max(finite_amps) if finite_amps else 0.0,
        "rows": rows,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def experiment_3_matched_baseline_routing(eng: Dict[str, Any], n_trials: int = 300) -> Dict[str, Any]:
    """Matched-baseline comparison: Arm A (ungrounded heuristic) vs Arm B (Genome 6-engine pipeline)."""
    t0 = time.perf_counter()
    rng = random.Random(42)

    # 4 heterogeneous servers; 4 adversarial demand-burst profiles
    base_mus = [12.0, 10.0, 9.0, 8.0]
    sla_threshold = 0.65
    unstable_penalty = 10.0

    arm_a_worst_waits: List[float] = []
    arm_b_worst_waits: List[float] = []
    arm_a_breaches = 0
    arm_b_breaches = 0
    arm_b_wins = 0
    ties = 0
    duality_gaps: List[float] = []
    arm_a_time_ms = 0.0
    arm_b_time_ms = 0.0

    for trial in range(n_trials):
        # Perturb server capacities slightly per trial
        mus = [round(m * rng.uniform(0.92, 1.08), 4) for m in base_mus]
        # 4 demand burst profiles targeting different servers
        burst_profiles = []
        for b in range(4):
            # Each profile puts heavy load on server b + moderate load on others
            loads = []
            for s in range(4):
                if s == b:
                    loads.append(round(mus[s] * rng.uniform(0.88, 1.04), 4))
                else:
                    loads.append(round(mus[s] * rng.uniform(0.45, 0.78), 4))
            burst_profiles.append(loads)

        # Ground-truth wait-time cost matrix C[server][burst_profile] via exact M/M/1
        cost_matrix: List[List[float]] = []
        for s in range(4):
            row_costs = []
            for b in range(4):
                q = eng["queue_mm1"]({"arrival_rate": burst_profiles[b][s], "service_rate": mus[s]})
                c = q["mean_wait_queue"] if q["stable"] else unstable_penalty
                row_costs.append(c)
            cost_matrix.append(row_costs)

        # --- Arm A (Baseline: no Genome access) ---
        # Uses linear utilization proxy (arrival/mu) averaged across profiles,
        # and picks capacity-proportional or uniform routing without minimax game solver.
        ta0 = time.perf_counter()
        inv_mean_util = []
        for s in range(4):
            mean_u = sum(burst_profiles[b][s] / mus[s] for b in range(4)) / 4.0
            inv_mean_util.append(max(0.05, 1.0 - mean_u))
        tot_w = sum(inv_mean_util)
        policy_a = [w / tot_w for w in inv_mean_util]
        arm_a_time_ms += (time.perf_counter() - ta0) * 1000.0

        # --- Arm B (Genome-Equipped: exact M/M/1 payoff + Regret Matching minimax) ---
        tb0 = time.perf_counter()
        # Convert costs to payoffs (higher is better for router)
        payoffs = [[-round(cost_matrix[s][b], 6) for b in range(4)] for s in range(4)]
        rm = eng["regret_matching"]({"payoffs": payoffs, "steps": 2500})
        policy_b = rm["row_policy"]
        duality_gaps.append(rm["duality_gap"])
        arm_b_time_ms += (time.perf_counter() - tb0) * 1000.0

        # Evaluate both policies against worst-case adversary (minimax expected cost)
        worst_a = max(sum(policy_a[s] * cost_matrix[s][b] for s in range(4)) for b in range(4))
        worst_b = max(sum(policy_b[s] * cost_matrix[s][b] for s in range(4)) for b in range(4))

        arm_a_worst_waits.append(worst_a)
        arm_b_worst_waits.append(worst_b)
        if worst_a > sla_threshold:
            arm_a_breaches += 1
        if worst_b > sla_threshold:
            arm_b_breaches += 1
        if worst_b + 1e-6 < worst_a:
            arm_b_wins += 1
        elif abs(worst_b - worst_a) <= 1e-6:
            ties += 1

    mean_a = sum(arm_a_worst_waits) / n_trials
    mean_b = sum(arm_b_worst_waits) / n_trials
    reduction_pct = (mean_a - mean_b) / mean_a * 100.0

    return {
        "n_trials": n_trials,
        "sla_threshold": sla_threshold,
        "arm_a_baseline": {
            "description": "Capacity-proportional linear-utilization proxy (no Genome)",
            "mean_worst_case_cost": round(mean_a, 4),
            "sla_breach_count": arm_a_breaches,
            "sla_breach_rate_pct": round(arm_a_breaches / n_trials * 100.0, 2),
            "mean_decision_ms": round(arm_a_time_ms / n_trials, 4),
        },
        "arm_b_genome": {
            "description": "Exact queue_mm1 payoff matrix + regret_matching minimax (2500 steps)",
            "mean_worst_case_cost": round(mean_b, 4),
            "sla_breach_count": arm_b_breaches,
            "sla_breach_rate_pct": round(arm_b_breaches / n_trials * 100.0, 2),
            "mean_duality_gap": round(sum(duality_gaps) / n_trials, 6),
            "max_duality_gap": round(max(duality_gaps), 6),
            "mean_decision_ms": round(arm_b_time_ms / n_trials, 4),
        },
        "delta": {
            "worst_case_cost_reduction_pct": round(reduction_pct, 2),
            "sla_breaches_prevented": arm_a_breaches - arm_b_breaches,
            "genome_win_rate_pct": round(arm_b_wins / n_trials * 100.0, 2),
            "ties": ties,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def experiment_4_causal_simpsons_paradox(eng: Dict[str, Any], n_episodes: int = 1200) -> Dict[str, Any]:
    """Confounded observational telemetry: Arm A (naive ATE) suffers Simpson's reversal; Arm B (causal.py) recovers true ATE."""
    t0 = time.perf_counter()
    rng = random.Random(42)

    # Structural DGP:
    # burst in {0 (low), 1 (med), 2 (high)} with P = [0.50, 0.30, 0.20]
    # Operators activate Genome routing (t=1) much more often during severe bursts:
    # P(t=1 | burst) = [0.15, 0.55, 0.85]
    # True SLA breach probability:
    # P(y=1 | burst, t=0) = [0.05, 0.35, 0.80]
    # True causal effect of Genome routing: reduces breach prob by -0.02, -0.18, -0.35 respectively
    # True population ATE = 0.50*(-0.02) + 0.30*(-0.18) + 0.20*(-0.35) = -0.1340
    p_t_given_b = {0: 0.15, 1: 0.55, 2: 0.85}
    p_y0_given_b = {0: 0.05, 1: 0.35, 2: 0.80}
    true_tau_b = {0: -0.02, 1: -0.18, 2: -0.35}
    true_pop_ate = 0.50 * (-0.02) + 0.30 * (-0.18) + 0.20 * (-0.35)

    rows: List[Dict[str, int]] = []
    for _ in range(n_episodes):
        u = rng.random()
        b = 0 if u < 0.50 else (1 if u < 0.80 else 2)
        t = 1 if rng.random() < p_t_given_b[b] else 0
        p_y = p_y0_given_b[b] + (true_tau_b[b] if t == 1 else 0.0)
        y = 1 if rng.random() < p_y else 0
        rows.append({"burst": b, "t": t, "y": y})

    # Arm A: naive unadjusted difference in means
    y_t1 = [r["y"] for r in rows if r["t"] == 1]
    y_t0 = [r["y"] for r in rows if r["t"] == 0]
    naive_ate = sum(y_t1) / len(y_t1) - sum(y_t0) / len(y_t0)

    # Arm B: Genome causal.estimate with backdoor adjustment on 'burst'
    base_proto = {
        "treatment": "t",
        "outcome": "y",
        "estimand": "ATE",
        "selection": "unselected",
        "confounders": ["burst"],
        "mediators": [],
        "colliders": [],
        "adjust": ["burst"],
        "observed": ["burst", "t", "y"],
        "edges": [["burst", "t"], ["burst", "y"], ["t", "y"]],
        "consistency": True,
        "exchangeability": True,
        "measurement": True,
        "temporal_order": True,
        "no_interference": True,
        "positivity": True,
    }
    res_adjusted = eng["causal_estimate"](base_proto, rows)

    # Negative control: omit 'burst' from adjust -> must ABSTAIN
    bad_proto = dict(base_proto, adjust=[])
    res_unadjusted_guard = eng["causal_estimate"](bad_proto, rows)

    return {
        "n_episodes": n_episodes,
        "true_population_ate": round(true_pop_ate, 4),
        "arm_a_naive_ate": round(naive_ate, 4),
        "arm_a_simpson_sign_reversal": naive_ate > 0.0 and true_pop_ate < 0.0,
        "arm_a_abs_bias": round(abs(naive_ate - true_pop_ate), 4),
        "arm_b_genome_status": res_adjusted["status"],
        "arm_b_genome_ate": round(res_adjusted["estimate"], 4),
        "arm_b_genome_ipw": round(res_adjusted["ipw"], 4),
        "arm_b_abs_bias": round(abs(res_adjusted["estimate"] - true_pop_ate), 4),
        "negative_control_unadjusted": {
            "status": res_unadjusted_guard["status"],
            "reason": res_unadjusted_guard.get("reason"),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def experiment_5_integration_blockers(eng: Dict[str, Any]) -> Dict[str, Any]:
    """Verify concrete integration blockers and our stdlib EngineEnvelope adapter fixes."""
    # Blocker 1: Heterogeneous error contracts
    env_queue_err = run_envelope("queue_mm1", eng["queue_mm1"], {"arrival_rate": -1.0, "service_rate": 5.0})
    env_causal_abstain = run_envelope(
        "causal",
        eng["causal_estimate"],
        {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "selection": "unselected",
            "confounders": ["c"],
            "mediators": [],
            "colliders": [],
            "adjust": [],
            "observed": ["c", "t", "y"],
            "edges": [["c", "t"], ["c", "y"], ["t", "y"]],
            "consistency": True,
            "exchangeability": True,
            "measurement": True,
            "temporal_order": True,
            "no_interference": True,
            "positivity": True,
        },
        [{"c": 0, "t": 0, "y": 1}, {"c": 0, "t": 1, "y": 2}],
    )
    # Blocker 2: Graph schema translation (ramsey -> connectivity -> push_sum)
    r5 = eng["ramsey"]({"nodes": 5})
    ir = GraphIR.from_ramsey(5, r5)
    conn_ok = eng["connectivity"](ir.to_connectivity())
    ps_ok = eng["push_sum"]({"initial": [1.0, 2.0, 3.0, 4.0, 5.0], "edges": ir.to_push_sum_edges(), "steps": 30})
    # Blocker 3: Uncertainty propagation across push_sum -> queue_mm1
    interval_demo = propagate_mm1_interval(
        eng["queue_mm1"], arrival_est=9.85, error_radius=0.20, service_rate=10.0
    )

    return {
        "blocker_1_envelope_normalization": {
            "queue_negative_arrival": {"status": env_queue_err["status"], "reason": env_queue_err["reason"]},
            "causal_unadjusted": {"status": env_causal_abstain["status"], "reason": env_causal_abstain["reason"]},
        },
        "blocker_2_graph_ir_roundtrip": {
            "ramsey_edges": len(ir.undirected_edges),
            "connectivity_components": conn_ok["component_sizes"],
            "push_sum_max_error_30_steps": round(ps_ok["max_error"], 8),
        },
        "blocker_3_interval_propagation": interval_demo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DartLab Genome 6-engine research lab suite.")
    parser.add_argument("--engine-dir", required=True, help="Path to DartLab-Genome/engines/six-engine-preview")
    parser.add_argument("--out", default="docs/results.json", help="Output JSON path")
    args = parser.parse_args()

    eng = load_engines(Path(args.engine_dir))
    results = {
        "meta": {
            "target_repo": "ivxxbeats/DartLab-Genome",
            "target_tag": "v0.1.0-preview",
            "target_commit": "31a25e2038fe7c1e89965b9f1e69ca21f9af3a29",
            "python_version": sys.version.split()[0],
            "seed": 42,
            "external_packages": 0,
        },
        "exp1_ramsey_connectivity": experiment_1_ramsey_connectivity(eng),
        "exp2_heavy_traffic_amplification": experiment_2_heavy_traffic_amplification(eng),
        "exp3_matched_baseline_routing": experiment_3_matched_baseline_routing(eng, n_trials=300),
        "exp4_causal_simpsons_paradox": experiment_4_causal_simpsons_paradox(eng, n_episodes=1200),
        "exp5_integration_blockers": experiment_5_integration_blockers(eng),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")
    print(
        json.dumps(
            {
                "exp1_ramsey_n5_edges": results["exp1_ramsey_connectivity"]["ramsey_n5"]["edge_count"],
                "exp2_max_amp": results["exp2_heavy_traffic_amplification"]["max_amplification_factor"],
                "exp2_stability_flips": results["exp2_heavy_traffic_amplification"]["stability_flips"],
                "exp3_cost_reduction_pct": results["exp3_matched_baseline_routing"]["delta"][
                    "worst_case_cost_reduction_pct"
                ],
                "exp3_win_rate_pct": results["exp3_matched_baseline_routing"]["delta"]["genome_win_rate_pct"],
                "exp4_naive_ate": results["exp4_causal_simpsons_paradox"]["arm_a_naive_ate"],
                "exp4_genome_ate": results["exp4_causal_simpsons_paradox"]["arm_b_genome_ate"],
                "exp4_true_ate": results["exp4_causal_simpsons_paradox"]["true_population_ate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
