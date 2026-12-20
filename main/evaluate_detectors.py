
import sys
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import wfdb

from src.ecg_loader import load_ecg_record, DATASET_DIR
from src.peak_detection import (
    detect_r_peaks_xqrs,
    detect_r_peaks_adaptive,
)


# =====================================
# 1. EVALUATION FUNCTION
# =====================================

def evaluate_peaks(detected_peaks, reference_peaks, tolerance):

    detected_peaks = np.sort(np.asarray(detected_peaks))
    reference_peaks = np.sort(np.asarray(reference_peaks))

    matched_detections = set()
    TP = 0
    FN = 0

    for reference in reference_peaks:

        possible_matches = [
            i for i, detected in enumerate(detected_peaks)
            if i not in matched_detections
            and abs(detected - reference) <= tolerance
        ]

        if possible_matches:
            best_match = min(
                possible_matches,
                key=lambda i: abs(detected_peaks[i] - reference)
            )

            matched_detections.add(best_match)
            TP += 1

        else:
            FN += 1

    FP = len(detected_peaks) - TP

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    sensitivity = TP / (TP + FN) if TP + FN > 0 else 0

    f1_score = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0
    )

    return TP, FP, FN, precision, sensitivity, f1_score


# =====================================
# 2. RECORDS TO EVALUATE
# =====================================

record_ids = [
    "100", "101", "102", "103", "104",
    "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115",
    "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201",
    "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214",
    "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231",
    "232", "233", "234"
]


# =====================================
# 3. EXPERT BEAT ANNOTATIONS
# =====================================

beat_symbols = {
    "N", "L", "R", "B", "A", "a", "J", "S",
    "V", "r", "F", "e", "j", "n", "E", "/",
    "f", "Q", "?"
}


# =====================================
# 4. BATCH COMPARISON
# =====================================

def main():

    results = []

    detectors = {
        "XQRS": detect_r_peaks_xqrs,
        "Adaptive": detect_r_peaks_adaptive,
    }

    print("\n========== XQRS vs ADAPTIVE EVALUATION ==========")

    for record_id in record_ids:

        print(f"\n========== Record {record_id} ==========")

        try:

            ecg_signal, fs, channel_names = load_ecg_record(record_id)

            record_path = DATASET_DIR / record_id

            annotations = wfdb.rdann(
                str(record_path),
                "atr"
            )

            reference_peaks = np.array([
                sample
                for sample, symbol in zip(
                    annotations.sample,
                    annotations.symbol
                )
                if symbol in beat_symbols
            ])

            tolerance = int(0.150 * fs)

            for detector_name, detector_function in detectors.items():

                print(f"\nDetector: {detector_name}")

                detected_peaks = detector_function(
                    ecg_signal,
                    fs,
                    channel_index=0
                )

                metrics = evaluate_peaks(
                    detected_peaks,
                    reference_peaks,
                    tolerance
                )

                TP, FP, FN, precision, sensitivity, f1_score = metrics

                result = {
                    "record_id": record_id,
                    "detector": detector_name,
                    "expert_beats": len(reference_peaks),
                    "detected_beats": len(detected_peaks),
                    "TP": TP,
                    "FP": FP,
                    "FN": FN,
                    "precision": precision,
                    "sensitivity": sensitivity,
                    "f1_score": f1_score,
                }

                results.append(result)

                print(f"Expert beats: {len(reference_peaks)}")
                print(f"Detected beats: {len(detected_peaks)}")
                print(f"TP: {TP}")
                print(f"FP: {FP}")
                print(f"FN: {FN}")
                print(f"Precision: {precision:.4f}")
                print(f"Sensitivity: {sensitivity:.4f}")
                print(f"F1-score: {f1_score:.4f}")

        except Exception as error:

            print(f"Could not evaluate record {record_id}")
            print(f"Error: {error}")

    # =====================================
    # 5. SAVE COMPARISON CSV
    # =====================================

    results_directory = PROJECT_DIR / "results"
    results_directory.mkdir(exist_ok=True)

    output_file = results_directory / "detector_comparison.csv"

    fieldnames = [
        "record_id",
        "detector",
        "expert_beats",
        "detected_beats",
        "TP",
        "FP",
        "FN",
        "precision",
        "sensitivity",
        "f1_score",
    ]

    with open(output_file, "w", newline="") as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nComparison results saved to:")
    print(output_file)

    # =====================================
    # 6. AGGREGATE COMPARISON
    # =====================================

    print("\n========== AGGREGATE COMPARISON ==========")

    for detector_name in detectors:

        detector_results = [
            result for result in results
            if result["detector"] == detector_name
        ]

        if not detector_results:
            continue

        macro_precision = np.mean([
            result["precision"] for result in detector_results
        ])

        macro_sensitivity = np.mean([
            result["sensitivity"] for result in detector_results
        ])

        macro_f1 = np.mean([
            result["f1_score"] for result in detector_results
        ])

        total_TP = sum(result["TP"] for result in detector_results)
        total_FP = sum(result["FP"] for result in detector_results)
        total_FN = sum(result["FN"] for result in detector_results)

        micro_precision = (
            total_TP / (total_TP + total_FP)
            if total_TP + total_FP > 0
            else 0
        )

        micro_sensitivity = (
            total_TP / (total_TP + total_FN)
            if total_TP + total_FN > 0
            else 0
        )

        micro_f1 = (
            2 * micro_precision * micro_sensitivity
            / (micro_precision + micro_sensitivity)
            if micro_precision + micro_sensitivity > 0
            else 0
        )

        print(f"\n--- {detector_name} ---")
        print(f"Records evaluated: {len(detector_results)}")

        print("\nMacro-average:")
        print(f"Precision: {macro_precision:.4f}")
        print(f"Sensitivity: {macro_sensitivity:.4f}")
        print(f"F1-score: {macro_f1:.4f}")

        print("\nMicro-average:")
        print(f"Precision: {micro_precision:.4f}")
        print(f"Sensitivity: {micro_sensitivity:.4f}")
        print(f"F1-score: {micro_f1:.4f}")


if __name__ == "__main__":
    main()
