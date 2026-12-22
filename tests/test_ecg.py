"""
test_ecg.py  (Member 4)  --  edge cases, error handling, end-to-end and
reference-comparison tests for the ECG + Dynamic Programming project.

Run from the project root (the folder that contains src/, main/, tests/):

    python -m unittest tests.test_ecg -v          # only this file
    python -m unittest discover -s tests -v       # every test file

WHAT IS TESTED (and why it matters for the report)
  1. TestDetectorEdgeCases   - flat / empty / NaN / too-short signals, wrong
                               channel, bad sampling rate, amplitude scaling,
                               inverted polarity, 40-180 bpm, T-waves + noise,
                               refractory period.
  2. TestFeatureEdgeCases    - too few peaks, exact window counts, known values.
  3. TestLoaderErrors        - missing record, int/str record ids.
  4. TestDPEdgeCases         - empty input, all-invalid windows, extreme rates,
                               inf/NaN features, parameter comparison.
  5. TestEndToEndSynthetic   - synthetic ECG with KNOWN rhythm episodes
                               (Normal -> Tachy -> Normal -> Brady) pushed through
                               detector -> features -> DP.
  6. TestReferenceComparison - detector and DP versus the MIT-BIH expert
                               annotations (needs the dataset folder).
  7. TestMainApplication     - the integrated app main/main.py: episodes,
                               full run on real records, command line, saving.
  8. TestGuiBackendIntegration - the GUI's backend adapter agrees with the CLI/DP.

The synthetic signals need no dataset, so they run anywhere.
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.ecg_loader import load_ecg_record, DATASET_DIR
from src.peak_detection import detect_r_peaks_adaptive
from src.feature_extraction import extract_features
from src.abnormality_scoring import NORMAL, TACHYCARDIA, BRADYCARDIA, DPParams
from src.dp_algorithm import classify_all_records
from src.dp_evaluation import summarize, count_state_changes

FS = 360  # MIT-BIH sampling rate (Hz)


# ----------------------------------------------------------------- helpers --
def quiet(function, *args, **kwargs):
    """Call a project function while hiding its print() output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def make_ecg(segments, fs=FS, amp=1.0, t_wave=0.0, noise=0.0,
             wander=0.0, seed=0):
    """
    Synthetic ECG made of Gaussian 'R-waves'.

    segments : list of (beats_per_minute, duration_seconds)
    t_wave   : T-wave height as a fraction of the R-wave (0 = none)
    noise    : standard deviation of white noise
    wander   : amplitude of a 0.3 Hz baseline wander

    Returns (signal, true_beat_samples, segment_boundaries_in_seconds).
    """
    rng = np.random.default_rng(seed)
    beats, bounds, t = [], [], 0.5
    for bpm, seconds in segments:
        start = t
        end = t + seconds
        while t < end:
            beats.append(t)
            t += 60.0 / bpm
        bounds.append((start, end))
    n = int((sum(s for _, s in segments) + 1.5) * fs)
    x = np.zeros(n)
    idx = np.arange(n)
    for b in beats:
        c = b * fs
        x += amp * np.exp(-0.5 * ((idx - c) / (0.012 * fs)) ** 2)
        if t_wave:
            x += t_wave * amp * np.exp(
                -0.5 * ((idx - (c + 0.25 * fs)) / (0.04 * fs)) ** 2)
    if noise:
        x += rng.normal(0, noise, n)
    if wander:
        x += wander * np.sin(2 * np.pi * 0.3 * idx / fs)
    return x, (np.array(beats) * fs).astype(int), bounds


def features_to_dp_table(peaks, record_id="SYN", window_size=10):
    """R-peaks -> DP input table (same columns as results/dp_input CSV)."""
    feats = quiet(extract_features, peaks, FS, window_size)
    df = pd.DataFrame(feats)
    df.insert(0, "window_index", range(len(df)))
    df.insert(0, "record_id", record_id)
    # window k spans peaks[k*W] .. peaks[k*W + W]
    df["start_time_s"] = [peaks[k * window_size] / FS for k in range(len(df))]
    df["end_time_s"] = [peaks[k * window_size + window_size] / FS
                        for k in range(len(df))]
    return df


def classify(df, params=None):
    """DP without writing any figure files."""
    return classify_all_records(df, params, generate_plots=False)


# ========================================================== 1. DETECTOR =====
class TestDetectorEdgeCases(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.x, cls.truth, _ = make_ecg([(75, 60)])

    def detect(self, signal, fs=FS, **kw):
        return quiet(detect_r_peaks_adaptive, signal, fs, **kw)

    def assert_matches_truth(self, peaks, truth, tol_s=0.05, count_slack=1):
        self.assertLessEqual(abs(len(peaks) - len(truth)), count_slack)
        for t in truth:   # every true beat has a detection within tol_s
            self.assertLessEqual(np.min(np.abs(peaks - t)), tol_s * FS)

    # ---- error handling -----------------------------------------------------
    def test_flat_signal_gives_no_peaks(self):
        self.assertEqual(len(self.detect(np.zeros(10 * FS))), 0)

    def test_empty_signal_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            self.detect(np.array([]))

    def test_too_short_signal_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.detect(np.ones(10))

    def test_nan_signal_raises_clear_error(self):
        bad = self.x.copy()
        bad[1000] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.detect(bad)

    def test_infinite_signal_raises_clear_error(self):
        bad = self.x.copy()
        bad[50] = np.inf
        with self.assertRaises(ValueError):
            self.detect(bad)

    def test_wrong_channel_index_raises(self):
        two = np.column_stack([self.x, self.x])
        with self.assertRaisesRegex(ValueError, "channel_index"):
            self.detect(two, channel_index=5)
        with self.assertRaises(ValueError):
            self.detect(two, channel_index=-1)

    def test_invalid_sampling_rate_raises(self):
        for bad_fs in (0, -360):
            with self.assertRaisesRegex(ValueError, "sampling_rate"):
                self.detect(self.x, fs=bad_fs)

    # ---- the "adaptive" claim -------------------------------------------------
    def test_amplitude_scale_invariance(self):
        """The old fixed-prominence detector (prominence = 0.5) fails here."""
        reference = self.detect(self.x)
        for scale in (0.01, 0.1, 10, 100):
            np.testing.assert_array_equal(self.detect(self.x * scale),
                                          reference, err_msg=f"scale={scale}")

    def test_inverted_polarity_is_still_detected(self):
        self.assert_matches_truth(self.detect(-self.x), self.truth)

    def test_heart_rates_from_40_to_180_bpm(self):
        for bpm in (40, 75, 120, 180):
            x, truth, _ = make_ecg([(bpm, 60)])
            with self.subTest(bpm=bpm):
                self.assert_matches_truth(self.detect(x), truth, count_slack=2)

    def test_robust_to_t_waves_noise_and_baseline_wander(self):
        x, truth, _ = make_ecg([(75, 60)], t_wave=0.4, noise=0.02, wander=0.5)
        self.assert_matches_truth(self.detect(x), truth)

    def test_two_channel_signal_uses_requested_channel(self):
        two = np.column_stack([np.zeros_like(self.x), self.x])
        np.testing.assert_array_equal(
            self.detect(two, channel_index=1), self.detect(self.x))

    # ---- refractory period --------------------------------------------------
    def test_spikes_100ms_apart_are_merged_into_one_beat(self):
        # (the detector's candidate stage already merges these; the pure-noise
        # test below is the one that guards the post-localisation refractory fix)
        z = np.zeros(10 * FS)
        n = np.arange(len(z))
        for c in (1000, 1036):                 # 36 samples = 100 ms apart
            z += np.exp(-0.5 * ((n - c) / 4.0) ** 2)
        for c in range(2000, 3500, FS):        # regular beats afterwards
            z += np.exp(-0.5 * ((n - c) / 4.0) ** 2)
        peaks = self.detect(z)
        self.assertEqual(int(np.sum((peaks > 900) & (peaks < 1100))), 1)

    def test_output_is_sorted_and_respects_200ms_on_pure_noise(self):
        noise = np.random.default_rng(3).normal(size=30 * FS)
        peaks = self.detect(noise)
        if len(peaks) > 1:
            self.assertTrue(np.all(np.diff(peaks) >= int(0.2 * FS)))


# ========================================================== 2. FEATURES =====
class TestFeatureEdgeCases(unittest.TestCase):

    def feats(self, peaks, **kw):
        return quiet(extract_features, peaks, FS, **kw)

    def test_zero_or_one_peak_raises(self):
        for peaks in ([], [100]):
            with self.assertRaises(ValueError):
                self.feats(peaks)

    def test_fewer_peaks_than_one_window_gives_empty_list(self):
        self.assertEqual(self.feats(np.arange(10) * 300), [])   # 9 RR < 10

    def test_window_count_formula(self):
        for n_peaks, expected in ((11, 1), (12, 1), (21, 2), (22, 2), (31, 3)):
            with self.subTest(n_peaks=n_peaks):
                self.assertEqual(
                    len(self.feats(np.arange(n_peaks) * 300)), expected)

    def test_regular_rhythm_gives_known_values(self):
        f = self.feats(np.arange(11) * 300)[0]   # RR = 300/360 s, i.e. 72 bpm
        self.assertAlmostEqual(f["mean_rr"], 300 / 360)
        self.assertAlmostEqual(f["mean_hr"], 72.0)
        self.assertAlmostEqual(f["std_rr"], 0.0)
        self.assertAlmostEqual(f["std_hr"], 0.0)
        self.assertAlmostEqual(f["mean_successive_rr_difference"], 0.0)

    def test_irregular_rhythm_has_positive_variability(self):
        peaks = np.cumsum([0] + [300, 400] * 5 + [300])[:11]
        f = self.feats(peaks)[0]
        self.assertGreater(f["std_rr"], 0)
        self.assertGreater(f["mean_successive_rr_difference"], 0)

    def test_invalid_window_size_raises(self):
        for bad in (0, -3, 2.5):
            with self.assertRaises(ValueError):
                self.feats(np.arange(30) * 300, window_size=bad)

    def test_custom_window_size(self):
        self.assertEqual(len(self.feats(np.arange(21) * 300, window_size=5)), 4)


# ============================================================ 3. LOADER =====
class TestLoaderErrors(unittest.TestCase):

    def test_missing_record_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            quiet(load_ecg_record, "999")

    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_record_id_as_int_or_string(self):
        a, fs_a, names_a = quiet(load_ecg_record, 100)
        b, fs_b, names_b = quiet(load_ecg_record, " 100 ")
        self.assertEqual(fs_a, 360)
        self.assertEqual(fs_a, fs_b)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.shape[1], 2)           # two ECG channels
        self.assertEqual(names_a, names_b)


# ================================================================ 4. DP =====
def table_from_hr(hr_values, record_id="X"):
    return pd.DataFrame({
        "record_id": record_id,
        "window_index": np.arange(len(hr_values)),
        "mean_rr": 60.0 / np.asarray(hr_values, float),
        "mean_hr": np.asarray(hr_values, float),
    })


class TestDPEdgeCases(unittest.TestCase):
    """More DP edge cases (the core DP maths is in test_dp_algorithm.py)."""

    def test_empty_input_raises_clear_error(self):
        empty = pd.DataFrame(columns=["record_id", "window_index", "mean_rr"])
        with self.assertRaisesRegex(ValueError, "no windows"):
            classify(empty)

    def test_all_invalid_windows_do_not_crash(self):
        df = table_from_hr([75] * 6)
        df["mean_rr"] = np.nan
        out = classify(df)
        self.assertEqual(len(out), 6)
        self.assertEqual(out.predicted_state_id.nunique(), 1)

    def test_extreme_heart_rates(self):
        out = classify(table_from_hr([10] * 4 + [300] * 4))
        self.assertTrue((out.predicted_state_id[:4] == BRADYCARDIA).all())
        self.assertTrue((out.predicted_state_id[4:] == TACHYCARDIA).all())

    def test_inf_and_nan_features_are_handled(self):
        df = table_from_hr([75] * 5)
        df.loc[2, ["mean_rr", "mean_hr"]] = [0.0, np.inf]   # duplicate peaks
        df.loc[3, "mean_rr"] = -1.0
        for source in ("mean_rr", "mean_hr"):
            out = classify(df, DPParams(hr_source=source))
            self.assertEqual(len(out), 5)
            self.assertTrue((out.predicted_state_id == NORMAL).all())

    def test_constant_normal_rhythm_never_changes_state(self):
        out = classify(table_from_hr([72] * 100))
        self.assertTrue((out.predicted_state_id == NORMAL).all())

    def test_single_window_record(self):
        out = classify(table_from_hr([130]))
        self.assertEqual(list(out.predicted_state_id), [TACHYCARDIA])

    def test_two_records_with_different_lengths(self):
        df = pd.concat([table_from_hr([75] * 3, "A"),
                        table_from_hr([40] * 7, "B")], ignore_index=True)
        out = classify(df)
        self.assertTrue((out[out.record_id == "A"].predicted_state_id == NORMAL).all())
        self.assertTrue((out[out.record_id == "B"].predicted_state_id == BRADYCARDIA).all())

    # ---- comparison of different parameters (required by the project PDF) ----
    def test_larger_switch_penalty_means_fewer_state_changes(self):
        rng = np.random.default_rng(0)
        hr = 100 + rng.normal(0, 4, 300)               # hovers on the border
        df = table_from_hr(hr)
        changes = [count_state_changes(
            classify(df, DPParams(switch_penalty=lam)).predicted_state_id)
            for lam in (0, 0.5, 1, 2, 4, 8)]
        self.assertTrue(all(a >= b for a, b in zip(changes, changes[1:])), changes)
        self.assertGreater(changes[0], 3 * changes[-1])

    def test_changing_the_normal_range_changes_the_label(self):
        df = table_from_hr([105] * 6)
        default = classify(df).predicted_state_id
        wider = classify(df, DPParams(normal_high_bpm=115)).predicted_state_id
        self.assertTrue((default == TACHYCARDIA).all())
        self.assertTrue((wider == NORMAL).all())

    def test_zero_penalty_gives_pure_threshold_behaviour(self):
        hr = [70, 130, 70, 130, 45, 70]
        out = classify(table_from_hr(hr), DPParams(switch_penalty=0))
        self.assertEqual(list(out.predicted_state_id),
                         [NORMAL, TACHYCARDIA, NORMAL, TACHYCARDIA, BRADYCARDIA, NORMAL])

    def test_same_input_gives_same_output(self):
        df = table_from_hr(100 + np.random.default_rng(1).normal(0, 6, 80))
        a = classify(df).predicted_state_id.to_numpy()
        b = classify(df).predicted_state_id.to_numpy()
        np.testing.assert_array_equal(a, b)


# ================================================== 5. END TO END (SYNTH) ===
class TestEndToEndSynthetic(unittest.TestCase):
    """
    Full chain with KNOWN truth:  synthetic ECG -> R-peaks -> features -> DP.
    Episodes: Normal 75 bpm, Tachy 140 bpm, Normal 75 bpm, Brady 45 bpm,
    each 90 s, with T-waves, noise and baseline wander.
    """

    @classmethod
    def setUpClass(cls):
        cls.segments = [(75, 90), (140, 90), (75, 90), (45, 90)]
        cls.expected = [NORMAL, TACHYCARDIA, NORMAL, BRADYCARDIA]
        x, cls.truth, cls.bounds = make_ecg(
            cls.segments, t_wave=0.25, noise=0.02, wander=0.3)
        cls.peaks = quiet(detect_r_peaks_adaptive, x, FS)
        cls.table = features_to_dp_table(cls.peaks)
        cls.out = classify(cls.table)

    def test_detector_finds_the_right_number_of_beats(self):
        self.assertLessEqual(abs(len(self.peaks) - len(self.truth)), 2)

    def test_every_window_deep_inside_an_episode_is_labelled_correctly(self):
        margin = 25.0        # ignore windows near a boundary (about 3 windows)
        checked = 0
        for (start, end), state in zip(self.bounds, self.expected):
            inside = self.out[(self.out.start_time_s >= start + margin) &
                              (self.out.end_time_s <= end - margin)]
            self.assertGreater(len(inside), 0)
            self.assertTrue((inside.predicted_state_id == state).all(),
                            f"episode {state}: {list(inside.predicted_state_id)}")
            checked += len(inside)
        self.assertGreater(checked, 12)      # make sure the test is not empty

    def test_dp_detects_all_three_rhythm_changes_in_order(self):
        states = self.out.predicted_state_id.to_numpy()
        runs = [states[0]] + [s for p, s in zip(states, states[1:]) if s != p]
        self.assertEqual(runs, self.expected)       # N -> T -> N -> B

    def test_each_change_is_found_within_three_windows_of_the_truth(self):
        for (start, _), state in list(zip(self.bounds, self.expected))[1:]:
            first = self.out[self.out.predicted_state_id == state].start_time_s
            nearest = np.min(np.abs(first.to_numpy() - start))
            self.assertLessEqual(nearest, 3 * 9.0)   # one window is about 8-13 s

    def test_steady_rhythm_gives_a_single_state(self):
        x, _, _ = make_ecg([(72, 120)], t_wave=0.25, noise=0.02)
        out = classify(features_to_dp_table(quiet(detect_r_peaks_adaptive, x, FS)))
        self.assertTrue((out.predicted_state_id == NORMAL).all())

    def test_dp_is_smoother_than_the_threshold_baseline_on_noisy_rhythm(self):
        # heart rate wobbling around 100 bpm: threshold flickers, DP holds on
        x, _, _ = make_ecg([(98, 60), (103, 60), (97, 60), (104, 60)],
                           t_wave=0.25, noise=0.02)
        out = classify(features_to_dp_table(quiet(detect_r_peaks_adaptive, x, FS)))
        self.assertLessEqual(count_state_changes(out.predicted_state_id),
                             count_state_changes(out.baseline_state_id))


# ========================================== 6. REFERENCE (MIT-BIH) ==========
@unittest.skipUnless((DATASET_DIR / "100.hea").exists(),
                     "MIT-BIH dataset folder not found")
class TestReferenceComparison(unittest.TestCase):
    """
    Part A - R-peak detection vs expert beat annotations (+-150 ms).
    Part B - DP rhythm states vs the window reference built from the
             expert beats (src/reference_labels.py).
    These are DIFFERENT tasks and are reported separately.
    """

    def detector_scores(self, record_id):
        import wfdb
        from main.evaluate_detectors import evaluate_peaks
        from src.reference_labels import BEAT_SYMBOLS
        ecg, fs, _ = quiet(load_ecg_record, record_id)
        detected = quiet(detect_r_peaks_adaptive, ecg, fs, channel_index=0)
        ann = wfdb.rdann(str(DATASET_DIR / record_id), "atr")
        ref = np.array([s for s, sym in zip(ann.sample, ann.symbol)
                        if sym in BEAT_SYMBOLS])
        tp, fp, fn, precision, sensitivity, f1 = evaluate_peaks(
            detected, ref, int(0.150 * fs))
        # each reference beat / detection may be used only once
        self.assertEqual(tp + fn, len(ref))
        self.assertEqual(tp + fp, len(detected))
        return precision, sensitivity, f1

    # ---- A. detector ---------------------------------------------------------
    def test_detector_on_clean_records_is_near_perfect(self):
        for rid in ("100", "101", "103", "113"):
            with self.subTest(record=rid):
                precision, sensitivity, f1 = self.detector_scores(rid)
                self.assertGreater(f1, 0.99)
                self.assertGreater(sensitivity, 0.99)

    def test_detector_on_a_hard_record_is_reported_not_hidden(self):
        # record 207 (ventricular flutter, noise) is known to be difficult;
        # we only require "clearly better than chance" and document the rest.
        _, sensitivity, f1 = self.detector_scores("207")
        self.assertGreater(f1, 0.85)
        self.assertGreater(sensitivity, 0.98)

    # ---- B. DP versus reference ---------------------------------------------
    @classmethod
    def dp_table(cls):
        if not hasattr(cls, "_dp"):
            from main.run_dp import load_dp_input
            from src.reference_labels import build_reference
            df = quiet(load_dp_input)
            ref = build_reference(df)
            ev = classify(df).merge(ref, on=["record_id", "window_index"])
            cls._dp = ev[ev.ref_state_id >= 0]
        return cls._dp

    def test_dp_on_a_normal_sinus_record_matches_reference(self):
        rec = self.dp_table()
        rec = rec[rec.record_id == "100"]
        self.assertGreater(len(rec), 100)
        self.assertGreater((rec.predicted_state_id == rec.ref_state_id).mean(), 0.98)

    def test_dp_overall_accuracy_and_clear_cut_accuracy(self):
        ev = self.dp_table()
        overall = summarize(ev.ref_state_id, ev.predicted_state_id)
        self.assertGreater(overall["accuracy"], 0.92)       # about 0.944 today
        clear = ev[(~ev.ref_mixed) & (~ev.ref_borderline)]
        self.assertGreater(
            summarize(clear.ref_state_id, clear.predicted_state_id)["accuracy"],
            0.98)                                           # about 0.991 today

    def test_dp_is_much_smoother_than_the_threshold_baseline(self):
        ev = self.dp_table()
        dp = sum(count_state_changes(g.predicted_state_id) for _, g in ev.groupby("record_id"))
        base = sum(count_state_changes(g.baseline_state_id) for _, g in ev.groupby("record_id"))
        self.assertLess(dp, 0.5 * base)                     # 260 vs 918 today

    def test_every_state_has_reference_windows_and_recall(self):
        ev = self.dp_table()
        pc = summarize(ev.ref_state_id, ev.predicted_state_id)["per_class"]
        self.assertTrue((pc["support"] > 0).all())
        self.assertTrue((pc["recall_sensitivity"] > 0.75).all())

    def test_reference_labels_are_not_in_the_dp_output_columns(self):
        from main.run_dp import load_dp_input
        out = classify(quiet(load_dp_input))
        self.assertFalse([c for c in out.columns if c.startswith("ref_")])


# ============================================ 7. THE FINAL APPLICATION ======
class TestMainApplication(unittest.TestCase):
    """main/main.py: the integrated app (load -> detect -> features -> DP -> report)."""

    @classmethod
    def setUpClass(cls):
        import main.main as app
        cls.app = app

    def cli(self, *argv):
        """Run main(argv) and return (exit_code, printed_text)."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.app.main(list(argv))
        return code, buffer.getvalue()

    # ---- state_episodes (no dataset needed) ----------------------------------
    @staticmethod
    def fake_prediction(states):
        n = len(states)
        return pd.DataFrame({
            "predicted_state_id": states,
            "start_time_s": np.arange(n) * 10.0,
            "end_time_s": np.arange(n) * 10.0 + 10.0,
        })

    def test_episodes_merge_consecutive_windows(self):
        ep = self.app.state_episodes(self.fake_prediction([0, 0, 1, 1, 1, 0]))
        self.assertEqual(list(ep.state_id), [NORMAL, TACHYCARDIA, NORMAL])
        self.assertEqual(list(ep.n_windows), [2, 3, 1])
        self.assertEqual(list(ep.start_time_s), [0.0, 20.0, 50.0])
        self.assertEqual(list(ep.duration_s), [20.0, 30.0, 10.0])

    def test_single_state_is_one_episode(self):
        ep = self.app.state_episodes(self.fake_prediction([2] * 5))
        self.assertEqual(len(ep), 1)
        self.assertEqual(ep.state_id.iloc[0], BRADYCARDIA)
        self.assertEqual(ep.n_windows.iloc[0], 5)

    def test_single_window_is_one_episode(self):
        self.assertEqual(len(self.app.state_episodes(self.fake_prediction([1]))), 1)

    # ---- full application on real records ---------------------------------------
    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_record_100_is_one_normal_episode(self):
        result = quiet(self.app.analyze_record, "100")
        self.assertEqual(len(result["episodes"]), 1)
        self.assertEqual(result["episodes"].state_id.iloc[0], NORMAL)
        self.assertGreater(result["reference"]["dp_accuracy"], 0.98)

    @unittest.skipUnless((DATASET_DIR / "208.hea").exists(), "dataset missing")
    def test_record_208_episodes_cover_every_window_exactly_once(self):
        result = quiet(self.app.analyze_record, 208)          # int id also works
        ep, n = result["episodes"], result["n_windows"]
        self.assertGreater(len(ep), 1)
        self.assertEqual(int(ep.n_windows.sum()), n)
        self.assertEqual(sum(result["windows_per_state"].values()), n)
        # consecutive episodes differ in state and touch each other in time
        self.assertTrue((ep.state_id.diff().dropna() != 0).all())
        np.testing.assert_allclose(ep.end_time_s.iloc[:-1].to_numpy(),
                                   ep.start_time_s.iloc[1:].to_numpy())

    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_reference_comparison_can_be_switched_off(self):
        result = quiet(self.app.analyze_record, "100", None, False)
        self.assertIsNone(result["reference"])
        self.assertFalse([c for c in result["predictions"].columns if c.startswith("ref_")])

    def test_unknown_record_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            quiet(self.app.analyze_record, "999")

    # ---- command line --------------------------------------------------------
    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_cli_success_and_report_text(self):
        code, text = self.cli("100", "--no-save")
        self.assertEqual(code, 0)
        self.assertIn("RECORD 100", text)
        self.assertIn("Rhythm episodes", text)
        self.assertIn("not diagnoses", text)

    def test_cli_unknown_record_returns_error_code_without_crashing(self):
        code, text = self.cli("999", "--no-save")
        self.assertEqual(code, 1)
        self.assertIn("not found", text)

    def test_cli_invalid_parameter_returns_code_2(self):
        code, text = self.cli("100", "--lam", "-1")
        self.assertEqual(code, 2)
        self.assertIn("Invalid parameter", text)

    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_cli_saves_csv_and_figure(self):
        import tempfile
        old_dir = self.app.ANALYSIS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            self.app.ANALYSIS_DIR = Path(tmp)
            try:
                code, _ = self.cli("100")
            finally:
                self.app.ANALYSIS_DIR = old_dir
            self.assertEqual(code, 0)
            csv = Path(tmp) / "record_100_states.csv"
            self.assertTrue(csv.exists())
            self.assertTrue((Path(tmp) / "record_100_states.png").exists())
            saved = pd.read_csv(csv, dtype={"record_id": str})
            for c in ("record_id", "window_index", "start_time_s",
                      "predicted_state_id", "predicted_state"):
                self.assertIn(c, saved.columns)

    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_cli_parameters_reach_the_dp(self):
        # an enormous switch penalty cannot create more episodes than the default
        default = quiet(self.app.analyze_record, "208", None, False)
        stiff = quiet(self.app.analyze_record, "208", DPParams(switch_penalty=8), False)
        self.assertLess(len(stiff["episodes"]), len(default["episodes"]))


    # ---- GUI launcher --------------------------------------------------------
    def test_gui_flag_reports_missing_pyside6_instead_of_crashing(self):
        from unittest import mock
        with mock.patch("importlib.util.find_spec", return_value=None):
            code, text = self.cli("--gui")
        self.assertEqual(code, 3)
        self.assertIn("PySide6", text)

# ======================= 8. GUI BACKEND (Member 3) <-> DP (Member 2) =========
@unittest.skipUnless((PROJECT_DIR / "gui" / "backend_adapter.py").exists(),
                     "gui/ folder not found")
class TestGuiBackendIntegration(unittest.TestCase):
    """
    The GUI never calls the DP directly; it goes through gui/backend_adapter.py.
    These tests check that the GUI path and the command-line path agree and
    that the adapter rejects bad input (no Qt window is opened).
    """

    @classmethod
    def setUpClass(cls):
        from gui import backend_adapter
        cls.ba = backend_adapter

    @unittest.skipUnless((DATASET_DIR / "208.hea").exists(), "dataset missing")
    def test_gui_and_cli_give_identical_state_sequences(self):
        from src.dp_input import build_windows_for_record
        windows = quiet(build_windows_for_record, "208")
        for lam in (0.5, 1.0, 2.0):
            with self.subTest(switch_penalty=lam):
                gui = quiet(self.ba.run_analysis, "mitbih", "208",
                            {"switch_penalty": lam, "sigma_bpm": 5.0, "hr_source": "mean_rr"})
                cli = classify(windows, DPParams(switch_penalty=lam))
                np.testing.assert_array_equal(
                    np.array(gui.optimal_path), cli.predicted_state_id.to_numpy())

    @unittest.skipUnless((DATASET_DIR / "100.hea").exists(), "dataset missing")
    def test_gui_result_is_internally_consistent(self):
        r = quiet(self.ba.run_analysis, "mitbih", "100")
        self.assertEqual(len(r.dp_table), len(r.optimal_path))
        self.assertEqual(sum(r.counts.values()), len(r.optimal_path))
        self.assertEqual(list(r.dp_table.columns), list(self.ba.DP_TABLE_COLUMNS))
        self.assertEqual(r.r_peaks.ndim, 1)
        # the optimal path starts at the cheapest final state of the DP table
        last = r.dp_table.iloc[-1]
        best = int(np.argmin([last.score_0, last.score_1, last.score_2]))
        self.assertEqual(r.optimal_path[-1], best)

    def test_gui_rejects_unknown_or_empty_sources(self):
        for source_type, value in (("mitbih", "999"), ("mitbih", ""),
                                   ("csv", "does_not_exist.csv"), ("pdf", "x")):
            with self.subTest(source=(source_type, value)):
                with self.assertRaises(ValueError):
                    quiet(self.ba.run_analysis, source_type, value)

    def test_gui_parameter_validation(self):
        for bad in ({"switch_penalty": -1}, {"switch_penalty": "abc"},
                    {"sigma_bpm": 0}, {"hr_source": "median_rr"}):
            with self.subTest(params=bad):
                with self.assertRaises(ValueError):
                    self.ba.validate_dp_params(bad)
        self.assertEqual(self.ba.validate_dp_params(None)["switch_penalty"], 1.0)

    def test_gui_refuses_a_csv_that_mixes_several_patients(self):
        import tempfile
        mixed = pd.concat([table_from_hr([75] * 5, "A"),
                           table_from_hr([75] * 5, "B")], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.csv"
            mixed.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "records"):
                quiet(self.ba.run_analysis, "csv", path)

    def test_gui_csv_mode_matches_backend_on_a_single_record_csv(self):
        import tempfile
        df = table_from_hr([75] * 5 + [130] * 6 + [75] * 5, "S1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "single.csv"
            df.to_csv(path, index=False)
            r = quiet(self.ba.run_analysis, "csv", path)
        expected = classify(df).predicted_state_id.to_numpy()
        np.testing.assert_array_equal(np.array(r.optimal_path), expected)

if __name__ == "__main__":
    unittest.main()
