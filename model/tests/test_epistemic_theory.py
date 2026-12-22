"""Unit tests for analytical thresholds and ex-ante epistemic groups."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epistemic_theory import (
    checking_threshold, classify_thresholds, critical_truth_probability,
    max_net_checking_advantage, population_shares, relative_stakes,
    threshold_from_degree, trust_diagnostics, ex_ante_sensitivity,
)
from trapmodel import p_trap
from prepare_twitter_network import reciprocal_largest_component, write_edge_csv
from ex_ante_sensitivity import degree_sequence_from_edges
from epistemic_inequality_experiments import _run_settings, run_experiment


class CheckingThresholdTests(unittest.TestCase):
    def test_baseline_reduces_to_paper_formula(self):
        s = np.array([0.5, 1.0, 2.0])
        got = checking_threshold(0.05, 1.0, 2.0, s, s)
        expected = (0.05 / s) * (1.0 + 0.5)
        np.testing.assert_allclose(got, expected)

    def test_different_gain_and_loss_stakes(self):
        got = checking_threshold(0.1, 2.0, 4.0, 2.0, 1.0)
        self.assertAlmostEqual(got, 0.1 * (1 / 4 + 1 / 4))

    def test_zero_stake_means_checking_cannot_pay(self):
        self.assertTrue(np.isinf(checking_threshold(0.1, 1.0, 2.0, 0.0, 1.0)))

    def test_degree_exponents(self):
        degree = np.array([5.0, 10.0, 20.0])
        gain_stake, loss_stake = relative_stakes(
            degree, gain_exponent=1.0, loss_exponent=0.0
        )
        np.testing.assert_allclose(gain_stake, degree / degree.mean())
        np.testing.assert_allclose(loss_stake, np.ones(3))
        threshold = threshold_from_degree(
            degree, 0.05, 1.0, 2.0, gain_exponent=1.0, loss_exponent=0.0
        )
        expected = 0.05 * (1 / gain_stake + 1 / (2 * loss_stake))
        np.testing.assert_allclose(threshold, expected)
        self.assertTrue(np.all(np.diff(threshold) < 0))

    def test_raw_degree_ignores_mean_normalizer(self):
        gain_stake, loss_stake = relative_stakes(
            [1.0, 2.0], mean_degree=10.0,
            gain_exponent=1.0, loss_exponent=0.0,
            normalize=False,
        )
        np.testing.assert_allclose(gain_stake, [1.0, 2.0])
        np.testing.assert_allclose(loss_stake, [1.0, 1.0])

    def test_exponent_zero_is_constant_stake(self):
        gain_stake, loss_stake = relative_stakes(
            [1, 2, 10], gain_exponent=0.0, loss_exponent=0.0
        )
        np.testing.assert_allclose(gain_stake, np.ones(3))
        np.testing.assert_allclose(loss_stake, np.ones(3))

    def test_invalid_payoffs_rejected(self):
        with self.assertRaises(ValueError):
            checking_threshold(-0.1, 1.0, 2.0)
        with self.assertRaises(ValueError):
            checking_threshold(0.1, 0.0, 2.0)


class PopulationPartitionTests(unittest.TestCase):
    def test_three_main_regimes(self):
        theta = np.array([0.1, 1 / 3, 0.4, 0.7, 0.8])
        masks = classify_thresholds(theta, true_quality=0.7, initial_trust=1 / 3)
        self.assertEqual(masks["initially_eligible_and_viable"].tolist(),
                         [True, False, False, False, False])
        self.assertEqual(masks["viable_but_initially_inactive"].tolist(),
                         [False, True, True, False, False])
        self.assertEqual(masks["priced_out_and_initially_inactive"].tolist(),
                         [False, False, False, True, True])
        shares = population_shares(theta, 0.7, 1 / 3)
        self.assertAlmostEqual(
            shares["frac_priced_out_and_initially_inactive"]
            + shares["frac_viable_but_initially_inactive"]
            + shares["frac_initially_eligible_and_viable"], 1.0
        )

    def test_optimistic_prior_case_is_partitioned(self):
        masks = classify_thresholds(
            np.array([0.2, 0.6, 0.9]), true_quality=0.5, initial_trust=0.7
        )
        self.assertEqual(masks["initially_eligible_but_not_viable"].tolist(),
                         [False, True, False])
        self.assertEqual(masks["priced_out_and_initially_inactive"].tolist(),
                         [False, False, True])

    def test_weighted_shares(self):
        shares = population_shares(
            [0.1, 0.4, 0.8], 0.7, 1 / 3, weights=[1, 2, 1]
        )
        self.assertAlmostEqual(shares["frac_initially_eligible_and_viable"], 0.25)
        self.assertAlmostEqual(shares["frac_viable_but_initially_inactive"], 0.5)
        self.assertAlmostEqual(shares["frac_priced_out_and_initially_inactive"], 0.25)


class PayoffIdentityTests(unittest.TestCase):
    def test_critical_probability_and_threshold_identity(self):
        self.assertAlmostEqual(critical_truth_probability(1.0, 2.0), 2 / 3)
        advantage = max_net_checking_advantage(
            0.05, 1.0, 2.0, informativeness=0.7
        )
        self.assertAlmostEqual(advantage, (2 / 3) * 0.7 - 0.05)
        theta = checking_threshold(0.05, 1.0, 2.0)
        self.assertGreater(0.7, theta)
        self.assertLessEqual(max_net_checking_advantage(
            0.05, 1.0, 2.0, informativeness=theta
        ), 1e-12)


class TrustDiagnosticTests(unittest.TestCase):
    def test_calibration_and_dispersion(self):
        d = trust_diagnostics([0.4, 0.7, 1.0], true_quality=0.7)
        self.assertAlmostEqual(d["trust_mean"], 0.7)
        self.assertGreater(d["trust_sd"], 0.0)
        self.assertAlmostEqual(d["trust_bias"], 0.0)
        self.assertAlmostEqual(d["trust_mse"], (0.3 ** 2 + 0.0 + 0.3 ** 2) / 3)


class FirstPassageTrapTests(unittest.TestCase):
    def test_bad_first_pair_can_trap_a_good_checker(self):
        # Starting J0 = 1/3; one false negative then one false alarm gives
        # posterior J = 0, below theta = 0.1. This two-observation sequence
        # has positive probability q*(1-tpr)*(1-q)*fpr.
        probability = p_trap(
            [0.1],
            prior=(2.0, 1.0, 1.0, 2.0),
            t=0.80,
            f=0.10,
            q=1 / 3,
            n_checks=2,
            n_mc=6000,
            seed=2026,
        )[0]
        self.assertGreater(probability, 0.0)



class TwitterNetworkPreparationTests(unittest.TestCase):
    def test_reciprocal_largest_component_filters_correctly(self):
        measure_ids = ["A", "B", "C", "D", "E", "F"]
        adjacency = {
            "A": ["A", "B", "C"],
            "B": ["A", "C"],
            "C": ["A", "B", "D"],  # C->D is not reciprocated
            "D": ["E"],
            "E": ["D"],
            "F": [],
            "X": ["A"],  # present in adjacency only; must be excluded
        }
        nodes, edges, diag = reciprocal_largest_component(measure_ids, adjacency)
        self.assertEqual(nodes, ["A", "B", "C"])
        self.assertEqual(edges, [("A", "B"), ("A", "C"), ("B", "C")])
        self.assertEqual(diag["eligible_nodes"], 6)
        self.assertEqual(diag["restricted_directed_arcs"], 9)
        self.assertEqual(diag["mutual_edges_all_components"], 4)
        self.assertEqual(diag["mutual_components"], 3)
        self.assertEqual(diag["largest_component_nodes"], 3)
        self.assertEqual(diag["largest_component_edges"], 3)

    def test_edge_csv_has_engine_schema_and_sorted_edges(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "edges.csv"
            write_edge_csv([("A", "B"), ("A", "C")], out)
            self.assertEqual(
                out.read_text(encoding="utf-8").splitlines(),
                ["id_1,id_2", "A,B", "A,C"],
            )


class ExAnteSensitivityTests(unittest.TestCase):
    def test_group_shares_partition_degree_sequence(self):
        rows = ex_ante_sensitivity(
            [5, 10, 20, 40],
            gain_exponents=(0.0, 1.0),
            loss_exponents=(0.0,),
            cost=0.3,
            gain=1.0,
            loss=2.0,
            true_quality=0.7,
            initial_trust=1.0 / 3.0,
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["n_agents"], 4)
            self.assertEqual(
                row["priced_out_and_initially_inactive_n"]
                + row["viable_but_initially_inactive_n"]
                + row["initially_eligible_and_viable_n"]
                + row["initially_eligible_but_not_viable_n"],
                4,
            )
            self.assertAlmostEqual(
                row["priced_out_and_initially_inactive_share"]
                + row["viable_but_initially_inactive_share"]
                + row["initially_eligible_and_viable_share"]
                + row["initially_eligible_but_not_viable_share"],
                1.0,
            )
        asymmetric = rows[1]
        self.assertEqual(asymmetric["priced_out_and_initially_inactive_n"], 2)
        self.assertEqual(asymmetric["viable_but_initially_inactive_n"], 1)
        self.assertEqual(asymmetric["initially_eligible_and_viable_n"], 1)

    def test_degree_sequence_reader_from_edge_csv(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edges.csv"
            path.write_text(
                "id_1,id_2\nA,B\nA,C\nB,C\nC,D\n",
                encoding="utf-8",
            )
            degree, edges = degree_sequence_from_edges(path)
            self.assertEqual(edges, 4)
            np.testing.assert_array_equal(degree, [1, 2, 2, 3])


class ExperimentResumeTests(unittest.TestCase):
    def _args(self, out, **overrides):
        from types import SimpleNamespace
        values = dict(
            network="hk", N=100, m=3, p_tri=0.5,
            T=100, burn=50, phi=0.3, cost=0.05, gain=1.0, loss=2.0,
            tpr=0.80, fpr=0.10, gain_exponents=(1.0,),
            loss_exponents=(1.0,), reps=1, seed0=1234,
            out=str(out), resume=True, checkpoint_every=1,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_resume_skips_completed_replicate(self):
        import json
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            args = self._args(tmp)
            out = Path(tmp)
            settings = _run_settings(args)
            (out / "run_manifest.json").write_text(
                json.dumps(settings), encoding="utf-8"
            )
            pd.DataFrame([{
                "network": "hk", "gamma_gain": 1.0, "gamma_loss": 1.0,
                "rep": 0, "seed": 1234,
            }]).to_csv(out / "runs.csv", index=False)

            with patch(
                "epistemic_inequality_experiments._one_run",
                side_effect=AssertionError("completed replicate was rerun"),
            ):
                raw, summary = run_experiment(args)

            self.assertEqual(len(raw), 1)
            self.assertEqual(int(summary.iloc[0]["n_reps"]), 1)
            self.assertTrue((out / "summary.csv").is_file())

    def test_resume_refuses_parameter_mismatch(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            args = self._args(tmp)
            (Path(tmp) / "run_manifest.json").write_text(
                json.dumps(_run_settings(args)), encoding="utf-8"
            )
            changed = self._args(tmp, cost=0.10)
            with self.assertRaisesRegex(ValueError, "do not match"):
                run_experiment(changed)


if __name__ == "__main__":
    unittest.main()
