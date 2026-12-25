"""Deterministic unit and regression tests for the 6-engine DartLab Genome research lab."""

import os
import unittest
from pathlib import Path

import lab_experiment as le
from adapters import GraphIR, propagate_mm1_interval, run_envelope

ENGINE_DIR = Path(
    os.environ.get(
        "DARTLAB_ENGINE_DIR",
        Path(__file__).resolve().parent.parent.parent.parent
        / "POIDH-DARTLAB-BREAK"
        / "DartLab-Genome"
        / "engines"
        / "six-engine-preview",
    )
)


class TestDartLabResearchLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eng = le.load_engines(ENGINE_DIR)

    def test_exp1_ramsey_c5_and_r33_bound(self) -> None:
        res = le.experiment_1_ramsey_connectivity(self.eng)
        self.assertEqual(res["ramsey_n5"]["status"], "COUNTEREXAMPLE")
        self.assertEqual(res["ramsey_n5"]["edge_count"], 5)
        self.assertNotEqual(res["ramsey_n6"]["status"], "COUNTEREXAMPLE")
        self.assertEqual(res["fragility_sweeps"]["ramsey_c5_k1"]["disconnect_rate"], 0.0)
        self.assertGreater(res["fragility_sweeps"]["ramsey_c5_k2"]["disconnect_rate"], 0.0)
        self.assertEqual(res["fragility_sweeps"]["complete_k5_k2"]["disconnect_rate"], 0.0)

    def test_exp2_heavy_traffic_amplification_exceeds_50x(self) -> None:
        res = le.experiment_2_heavy_traffic_amplification(self.eng)
        self.assertGreater(res["max_amplification_factor"], 50.0)
        self.assertGreater(res["stability_flips"], 0)
        self.assertGreater(res["interval_ambiguous_cases"], 0)

    def test_exp3_matched_baseline_genome_outperforms_heuristic(self) -> None:
        res = le.experiment_3_matched_baseline_routing(self.eng, n_trials=100)
        self.assertLess(
            res["arm_b_genome"]["mean_worst_case_cost"],
            res["arm_a_baseline"]["mean_worst_case_cost"],
        )
        self.assertGreater(res["delta"]["worst_case_cost_reduction_pct"], 20.0)
        self.assertGreater(res["delta"]["genome_win_rate_pct"], 90.0)
        self.assertLess(res["arm_b_genome"]["max_duality_gap"], 0.25)

    def test_exp4_causal_recovers_simpsons_paradox(self) -> None:
        res = le.experiment_4_causal_simpsons_paradox(self.eng, n_episodes=1200)
        self.assertTrue(res["arm_a_simpson_sign_reversal"])
        self.assertLess(res["arm_b_genome_ate"], 0.0)
        self.assertLess(res["arm_b_abs_bias"], res["arm_a_abs_bias"] / 3.0)
        self.assertEqual(res["negative_control_unadjusted"]["status"], "ABSTAIN")

    def test_exp5_adapters_normalize_contracts_and_intervals(self) -> None:
        res = le.experiment_5_integration_blockers(self.eng)
        self.assertEqual(res["blocker_1_envelope_normalization"]["queue_negative_arrival"]["status"], "ERROR")
        self.assertEqual(res["blocker_1_envelope_normalization"]["causal_unadjusted"]["status"], "ABSTAIN")
        self.assertEqual(res["blocker_2_graph_ir_roundtrip"]["connectivity_components"], [5])
        self.assertTrue(res["blocker_3_interval_propagation"]["stability_ambiguous"])

    def test_graph_ir_node_removal_filters_incident_edges(self) -> None:
        ir = GraphIR(nodes=4, undirected_edges=((0, 1), (1, 2), (2, 3), (3, 0)))
        directed = ir.to_push_sum_edges(removed=[1])
        self.assertEqual(directed, [[2, 3], [3, 2], [3, 0], [0, 3]])

    def test_run_envelope_passes_ok_payload(self) -> None:
        env = run_envelope("queue_mm1", self.eng["queue_mm1"], {"arrival_rate": 4.0, "service_rate": 10.0})
        self.assertEqual(env["status"], "OK")
        self.assertIsNone(env["reason"])
        self.assertTrue(env["payload"]["stable"])

    def test_propagate_mm1_interval_detects_stable_regime(self) -> None:
        iv = propagate_mm1_interval(self.eng["queue_mm1"], arrival_est=5.0, error_radius=0.1, service_rate=10.0)
        self.assertFalse(iv["stability_ambiguous"])
        self.assertLess(iv["wait_queue_low"], iv["wait_queue_mid"])
        self.assertLess(iv["wait_queue_mid"], iv["wait_queue_high"])


if __name__ == "__main__":
    unittest.main()
