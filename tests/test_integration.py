"""
Integration tests on the REAL data (needs results/dp_input/ecg_feature_windows.csv
and the MIT-BIH dataset folder; the CSV is rebuilt automatically if missing).
"""
import ast
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from main import config as cfg
from main.run_dp import load_dp_input
from src.abnormality_scoring import STATE_NAMES
from src.dp_algorithm import classify_all_records
from src.dp_evaluation import confusion_matrix, summarize
from src.reference_labels import build_reference

FEATURES = ["mean_rr", "std_rr", "mean_hr", "std_hr", "mean_successive_rr_difference"]


class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dp_input()
        cls.pred = classify_all_records(cls.df, generate_plots=False)

    def test_input_csv_is_clean_and_chronological(self):
        d = self.df
        self.assertFalse(d[FEATURES].isna().any().any())
        self.assertTrue(np.isfinite(d[FEATURES].to_numpy()).all())
        self.assertEqual(d.record_id.nunique(), 48)
        for rid, g in d.groupby("record_id"):
            self.assertTrue(np.array_equal(g.window_index.to_numpy(), np.arange(len(g))), rid)
            self.assertTrue((g.start_sample.diff().dropna() > 0).all(), rid)
            self.assertTrue((g.end_sample > g.start_sample).all(), rid)

    def test_features_match_member1_csvs(self):
        for rid in ("100", "208", "231"):
            m1 = pd.read_csv(cfg.RESULTS_DIR / f"adaptive_features_{rid}.csv")
            mine = self.df[self.df.record_id == rid]
            self.assertEqual(len(m1), len(mine))
            for c in FEATURES:
                np.testing.assert_allclose(m1[c], mine[c], atol=1e-9)

    def test_one_state_per_window_and_valid_ids(self):
        self.assertEqual(len(self.pred), len(self.df))
        self.assertTrue(self.pred.predicted_state_id.isin([0, 1, 2]).all())
        self.assertTrue((self.pred.predicted_state ==
                         self.pred.predicted_state_id.map(STATE_NAMES)).all())

    def test_each_record_decoded_independently(self):
        for rid in ("100", "207"):
            alone = classify_all_records(
                self.df[self.df.record_id == rid],
                generate_plots=False
            )
            full = self.pred[self.pred.record_id == rid]
            np.testing.assert_array_equal(alone.predicted_state_id.to_numpy(),
                                          full.predicted_state_id.to_numpy())

    def test_dp_can_change_state_on_real_data(self):
        n_changed = sum(g.predicted_state_id.nunique() > 1 for _, g in self.pred.groupby("record_id"))
        self.assertGreater(n_changed, 10)
        self.assertEqual(set(self.pred.predicted_state_id), {0, 1, 2})

    def test_output_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.csv"; self.pred.to_csv(p, index=False)
            back = pd.read_csv(p, dtype={"record_id": str})
            self.assertEqual(len(back), len(self.pred))
            for c in ("record_id", "window_index", "start_time_s", "end_time_s",
                      "predicted_state", "predicted_state_id"):
                self.assertIn(c, back.columns)

    # ----- no label leakage -------------------------------------------------
    def test_dp_modules_never_import_annotation_code(self):
        for name in ("dp_algorithm", "backtracking", "abnormality_scoring"):
            tree = ast.parse((PROJECT_DIR / "src" / f"{name}.py").read_text())
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    imported.add(node.module)
            self.assertFalse({"wfdb", "src.reference_labels", "src.dp_evaluation"} & imported, name)

    def test_predictions_do_not_change_when_reference_is_destroyed(self):
        # DP input has no reference columns at all ...
        self.assertFalse([c for c in self.df.columns if c.startswith("ref_")])
        # ... and adding garbage reference columns cannot change the output.
        noisy = self.df.copy(); noisy["ref_state_id"] = np.random.default_rng(0).integers(0, 3, len(noisy))
        again = classify_all_records(noisy)
        np.testing.assert_array_equal(again.predicted_state_id, self.pred.predicted_state_id)

    # ----- evaluation ----------------------------------------------------------
    def test_reference_alignment_and_metrics(self):
        ref = build_reference(self.df[self.df.record_id.isin(["100", "101"])])
        sub = self.df[self.df.record_id.isin(["100", "101"])]
        self.assertEqual(len(ref), len(sub))
        self.assertTrue((ref.record_id.to_numpy() == sub.record_id.to_numpy()).all())
        self.assertTrue((ref.window_index.to_numpy() == sub.window_index.to_numpy()).all())
        # record 100 (~75 bpm sinus rhythm) must be reference-Normal everywhere
        self.assertTrue((ref[ref.record_id == "100"].ref_state_id == 0).all())
        cm = confusion_matrix([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 0, 2])
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [1, 0, 2]])
        self.assertAlmostEqual(summarize([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 0, 2])["accuracy"], 4 / 6)


if __name__ == "__main__":
    unittest.main()
