
import unittest
import numpy as np
import wfdb

from src.ecg_loader import load_ecg_record
from src.peak_detection import detect_r_peaks_adaptive
from main.evaluate_detectors import evaluate_peaks, DATASET_DIR


class TestPeakValidation(unittest.TestCase):

    BEAT_SYMBOLS = {
        "N", "L", "R", "B", "A", "a", "J", "S",
        "V", "r", "F", "e", "j", "n", "E", "/", "f", "Q", "?"
    }

    def validate_record(self, record_id):
        # Load ECG record
        ecg_signal, sampling_rate, channel_names = load_ecg_record(record_id)

        # Detect R-peaks using adaptive detector
        detected_peaks = detect_r_peaks_adaptive(
            ecg_signal,
            sampling_rate,
            channel_index=0
        )

        # Load expert annotations
        record_path = DATASET_DIR / record_id
        annotations = wfdb.rdann(str(record_path), "atr")

        reference_peaks = np.array([
            sample
            for sample, symbol in zip(
                annotations.sample,
                annotations.symbol
            )
            if symbol in self.BEAT_SYMBOLS
        ])

        # Matching tolerance: 150 milliseconds
        tolerance = int(0.150 * sampling_rate)

        results = evaluate_peaks(
            detected_peaks,
            reference_peaks,
            tolerance
        )

        tp, fp, fn, precision, sensitivity, f1 = results

        print(f"\nRecord: {record_id}")
        print(f"Detected peaks: {len(detected_peaks)}")
        print(f"Reference peaks: {len(reference_peaks)}")
        print(f"TP: {tp}, FP: {fp}, FN: {fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Sensitivity: {sensitivity:.4f}")
        print(f"F1-score: {f1:.4f}")

        self.assertGreater(len(detected_peaks), 0)
        self.assertGreater(len(reference_peaks), 0)

        return results

    def test_adaptive_detector_against_expert_annotations(self):
        # Original single-record test
        record_id = "113"

        results = self.validate_record(record_id)

        tp, fp, fn, precision, sensitivity, f1 = results

        self.assertGreaterEqual(tp, 0)
        self.assertGreaterEqual(fp, 0)
        self.assertGreaterEqual(fn, 0)

        self.assertGreaterEqual(precision, 0.0)
        self.assertLessEqual(precision, 1.0)

        self.assertGreaterEqual(sensitivity, 0.0)
        self.assertLessEqual(sensitivity, 1.0)

        self.assertGreaterEqual(f1, 0.0)
        self.assertLessEqual(f1, 1.0)
        self.assertGreater(f1, 0.99)

    def test_adaptive_detector_multiple_records(self):
        # Multi-record adaptive validation
        record_ids = ["100", "101", "103", "105", "113"]

        all_results = []

        print("\n--- Adaptive Detector Batch Validation ---")

        for record_id in record_ids:
            results = self.validate_record(record_id)
            all_results.append(results)

        # Calculate average metrics across records
        avg_precision = np.mean([r[3] for r in all_results])
        avg_sensitivity = np.mean([r[4] for r in all_results])
        avg_f1 = np.mean([r[5] for r in all_results])

        print("\n--- Adaptive Detector Overall Results ---")
        print(f"Records tested: {len(record_ids)}")
        print(f"Average Precision: {avg_precision:.4f}")
        print(f"Average Sensitivity: {avg_sensitivity:.4f}")
        print(f"Average F1-score: {avg_f1:.4f}")

        self.assertGreater(avg_f1, 0.99)
        self.assertGreater(avg_sensitivity, 0.99)
        self.assertGreater(avg_precision, 0.98)


if __name__ == "__main__":
    unittest.main()
