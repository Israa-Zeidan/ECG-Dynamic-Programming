"""
Unit tests for the DP (Member 2).  Run from the project root with either
    python -m unittest discover -s tests -v
    python -m pytest tests -v
"""
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.abnormality_scoring import (
    NORMAL, TACHYCARDIA, BRADYCARDIA, NUM_STATES, STATE_NAMES, DPParams,
    window_heart_rate, observation_costs, transition_costs, threshold_baseline)
from src.dp_algorithm import viterbi, viterbi_tables, classify_all_records
from src.backtracking import backtrack


def total_cost(path, obs, trans):
    c = obs[0, path[0]]
    for t in range(1, len(path)):
        c += trans[path[t - 1], path[t]] + obs[t, path[t]]
    return c


class TestObservationCosts(unittest.TestCase):
    def setUp(self):
        self.p = DPParams()

    def test_each_state_is_free_inside_its_own_range(self):
        obs = observation_costs(np.array([75.0, 130.0, 45.0]), self.p)
        self.assertEqual(obs[0, NORMAL], 0)
        self.assertEqual(obs[1, TACHYCARDIA], 0)
        self.assertEqual(obs[2, BRADYCARDIA], 0)

    def test_cost_increases_with_distance_from_range(self):
        obs = observation_costs(np.array([105.0, 110.0, 120.0]), self.p)
        self.assertTrue(obs[0, NORMAL] < obs[1, NORMAL] < obs[2, NORMAL])

    def test_borderline_rate_is_cheap_for_both_neighbours(self):
        obs = observation_costs(np.array([100.0, 60.0]), self.p)
        self.assertEqual(obs[0, NORMAL], 0); self.assertEqual(obs[0, TACHYCARDIA], 0)
        self.assertEqual(obs[1, NORMAL], 0); self.assertEqual(obs[1, BRADYCARDIA], 0)

    def test_sigma_gives_half_cost(self):
        p = self.p  # 105 bpm = sigma(5) above 100 -> normal costs 0.5
        self.assertAlmostEqual(observation_costs(np.array([105.0]), p)[0, NORMAL], 0.5)

    def test_cost_is_capped_and_nonnegative(self):
        obs = observation_costs(np.array([300.0, 5.0]), self.p)
        self.assertTrue((obs >= 0).all()); self.assertTrue((obs <= self.p.cost_cap).all())

    def test_nan_window_carries_no_evidence(self):
        obs = observation_costs(np.array([75.0, np.nan, 75.0]), self.p)
        self.assertTrue((obs[1] == 0).all())

    def test_heart_rate_from_features_flags_bad_values(self):
        f = pd.DataFrame({"mean_rr": [0.8, 0.0, np.nan, -1.0, np.inf],
                          "mean_hr": [75, 1, 1, 1, 1]})
        hr = window_heart_rate(f, DPParams())
        self.assertAlmostEqual(hr[0], 75.0)
        # 60/0 = inf, NaN, negative, and 60/inf = 0 are all unusable
        self.assertTrue(np.isnan(hr[1:]).all())


class TestTransitionCosts(unittest.TestCase):
    def test_matrix_properties(self):
        p = DPParams(switch_penalty=2.0, brady_tachy_factor=2.0)
        m = transition_costs(p)
        self.assertTrue((np.diag(m) == 0).all())
        self.assertTrue(np.allclose(m, m.T))
        self.assertEqual(m[NORMAL, TACHYCARDIA], 2.0)
        self.assertEqual(m[BRADYCARDIA, TACHYCARDIA], 4.0)


class TestViterbi(unittest.TestCase):
    def test_matches_brute_force_on_random_problems(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            T = int(rng.integers(1, 8))
            obs = rng.random((T, NUM_STATES)) * 5
            trans = rng.random((NUM_STATES, NUM_STATES)) * 3
            path, cost, _, _ = viterbi(obs, trans)
            best = min(total_cost(c, obs, trans)
                       for c in itertools.product(range(NUM_STATES), repeat=T))
            self.assertAlmostEqual(cost, best)
            self.assertAlmostEqual(total_cost(path, obs, trans), best)

    def test_base_case_and_recurrence_by_hand(self):
        obs = np.array([[1.0, 5.0, 5.0], [4.0, 0.0, 9.0]])
        trans = np.array([[0, 2, 2], [2, 0, 4], [2, 4, 0]], float)
        D, B = viterbi_tables(obs, trans)
        np.testing.assert_allclose(D[0], [1, 5, 5])
        # D[1,T] = 0 + min(1+2, 5+0, 5+4) = 3 coming from Normal
        self.assertAlmostEqual(D[1, TACHYCARDIA], 3.0); self.assertEqual(B[1, TACHYCARDIA], NORMAL)
        # D[1,N] = 4 + min(1+0, 5+2, 5+2) = 5 from Normal
        self.assertAlmostEqual(D[1, NORMAL], 5.0); self.assertEqual(B[1, NORMAL], NORMAL)

    def test_backtrack_returns_one_state_per_window(self):
        D, B = viterbi_tables(np.random.default_rng(0).random((9, 3)), transition_costs(DPParams()))
        path = backtrack(D, B)
        self.assertEqual(len(path), 9); self.assertTrue(set(path) <= {0, 1, 2})

    def test_zero_penalty_equals_threshold_baseline(self):
        p = DPParams(switch_penalty=0.0)
        hr = np.array([72, 110, 55, 99, 101, 61, 59, 140.0])
        obs = observation_costs(hr, p)
        path, *_ = viterbi(obs, transition_costs(p))
        # ties may resolve differently, so compare TOTAL cost, not labels
        self.assertAlmostEqual(total_cost(path, obs, transition_costs(p)),
                               obs[np.arange(len(hr)), threshold_baseline(obs)].sum())

    def test_isolated_mild_outlier_is_smoothed_but_sustained_change_is_kept(self):
        p = DPParams(switch_penalty=2.0)
        hr = np.array([75] * 5 + [108] + [75] * 5, float)       # 1 mildly fast window
        path, *_ = viterbi(observation_costs(hr, p), transition_costs(p))
        self.assertTrue((path == NORMAL).all())
        hr = np.array([75] * 5 + [125] * 5 + [75] * 5, float)   # real episode
        path, *_ = viterbi(observation_costs(hr, p), transition_costs(p))
        self.assertTrue((path[5:10] == TACHYCARDIA).all())
        self.assertTrue((path[:5] == NORMAL).all() and (path[10:] == NORMAL).all())

    def test_can_reach_all_three_states(self):
        p = DPParams()
        hr = np.array([75] * 4 + [130] * 4 + [75] * 4 + [45] * 4, float)
        path, *_ = viterbi(observation_costs(hr, p), transition_costs(p))
        self.assertEqual(set(path), {NORMAL, TACHYCARDIA, BRADYCARDIA})

    def test_huge_switch_penalty_forces_single_state(self):
        p = DPParams(switch_penalty=1e6)
        hr = np.array([75] * 4 + [130] * 4, float)
        path, *_ = viterbi(observation_costs(hr, p), transition_costs(p))
        self.assertEqual(len(set(path)), 1)

    def test_nan_window_keeps_surrounding_state(self):
        p = DPParams()
        hr = np.array([130, 130, np.nan, 130, 130], float)
        path, *_ = viterbi(observation_costs(hr, p), transition_costs(p))
        self.assertTrue((path == TACHYCARDIA).all())

    def test_single_window(self):
        path, cost, _, _ = viterbi(observation_costs(np.array([40.0]), DPParams()),
                                   transition_costs(DPParams()))
        self.assertEqual(list(path), [BRADYCARDIA]); self.assertEqual(cost, 0.0)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError): viterbi_tables(np.zeros((0, 3)), np.zeros((3, 3)))
        with self.assertRaises(ValueError): viterbi_tables(np.zeros((4, 3)), np.zeros((2, 2)))
        with self.assertRaises(ValueError): viterbi_tables(np.full((2, 3), np.nan), np.zeros((3, 3)))
        with self.assertRaises(ValueError): DPParams(sigma_bpm=0).validate()
        with self.assertRaises(ValueError): DPParams(normal_low_bpm=100, normal_high_bpm=60).validate()
        with self.assertRaises(ValueError): DPParams(hr_source="bogus").validate()


class TestClassifyAllRecords(unittest.TestCase):
    def _df(self):
        rows = []
        for rid, rates in (("A", [75, 75, 130, 130, 75]), ("B", [45, 45, 45, 75])):
            for k, hr in enumerate(rates):
                rows.append({"record_id": rid, "window_index": k,
                             "mean_rr": 60 / hr, "mean_hr": hr})
        return pd.DataFrame(rows)

    def test_records_are_independent_and_columns_added(self):
        df = self._df()
        both = classify_all_records(df)
        only_b = classify_all_records(df[df.record_id == "B"])
        pd.testing.assert_series_equal(
            both[both.record_id == "B"].predicted_state_id.reset_index(drop=True),
            only_b.predicted_state_id.reset_index(drop=True))
        for c in ("predicted_state_id", "predicted_state", "heart_rate_used_bpm"):
            self.assertIn(c, both.columns)
        self.assertEqual(len(both), len(df))

    def test_state_names_match_ids(self):
        out = classify_all_records(self._df())
        for _, r in out.iterrows():
            self.assertEqual(r.predicted_state, STATE_NAMES[r.predicted_state_id])

    def test_shuffled_rows_are_put_back_in_chronological_order(self):
        df = self._df().sample(frac=1, random_state=3)
        out = classify_all_records(df)
        for _, g in out.groupby("record_id"):
            self.assertTrue(g.window_index.is_monotonic_increasing)

    def test_gap_in_window_index_is_rejected(self):
        df = self._df(); df = df[~((df.record_id == "A") & (df.window_index == 2))]
        with self.assertRaises(ValueError): classify_all_records(df)

    def test_missing_columns_rejected(self):
        with self.assertRaises(ValueError):
            classify_all_records(self._df().drop(columns=["window_index"]))


if __name__ == "__main__":
    unittest.main()
