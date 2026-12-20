# main/batch_evaluate_detectors.py

import sys
import csv
from pathlib import Path

import numpy as np
import wfdb

# Ensure the project root is available for imports
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.ecg_loader import load_ecg_record, DATASET_DIR
from src.peak_detection import (
    detect_r_peaks_adaptive,
    detect_r_peaks_xqrs
)


# ==========================================
# CONFIGURATION
# ==========================================

TOLERANCES_MS = [150, 75]

RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_FILE = RESULTS_DIR / "batch_detector_evaluation.csv"

# Standard MIT-BIH beat annotation symbols
BEAT_SYMBOLS = {
    "N", "L", "R", "B", "A", "a", "J", "S",
    "V", "r", "F", "e", "j", "n", "E", "/",
    "f", "Q", "?"
}


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_peaks(detected_peaks, reference_peaks, tolerance):
    """
    One-to-one matching between detected peaks
    and expert reference annotations.
    """

    detected = np.sort(np.asarray(detected_peaks, dtype=int))
    reference = np.sort(np.asarray(reference_peaks, dtype=int))

    i = 0
    j = 0

    TP = 0
    FP = 0
    FN = 0

    while i < len(detected) and j < len(reference):

        difference = detected[i] - reference[j]

        if abs(difference) <= tolerance:

            TP += 1
            i += 1
            j += 1

        elif difference < -tolerance:

            # Detection is too early to match this reference
            FP += 1
            i += 1

        else:

            # Reference annotation was missed
            FN += 1
            j += 1

    # Count remaining unmatched detections
    FP += len(detected) - i

    # Count remaining unmatched references
    FN += len(reference) - j

    precision = TP / (TP + FP) if TP + FP > 0 else 0

    sensitivity = TP / (TP + FN) if TP + FN > 0 else 0

    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0
    )

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Precision": precision,
        "Sensitivity": sensitivity,
        "F1": f1
    }


# ==========================================
# LOAD EXPERT ANNOTATIONS
# ==========================================

def load_reference_peaks(record_id):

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
        if symbol in BEAT_SYMBOLS
    ], dtype=int)

    return reference_peaks


# ==========================================
# MAIN BATCH EVALUATION
# ==========================================

def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    # Discover available ECG records
    record_files = list(DATASET_DIR.glob("*.hea"))

    record_ids = sorted(
        [record_file.stem for record_file in record_files],
        key=lambda x: int(x) if x.isdigit() else x
    )

    if not record_ids:
        print("No ECG records found in dataset folder.")
        return

    print("\n======================================")
    print("     BATCH DETECTOR EVALUATION")
    print("======================================")

    print("Records found:", len(record_ids))
    print("Tolerances:", TOLERANCES_MS, "ms")

    results = []

    for record_id in record_ids:

        print(f"\nProcessing record {record_id}...")

        try:

            # 1. Load ECG
            ecg_signal, fs, channel_names = load_ecg_record(
                record_id
            )

            # 2. Detect R-peaks
            adaptive_peaks = detect_r_peaks_adaptive(
                ecg_signal,
                fs,
                channel_index=0
            )

            xqrs_peaks = detect_r_peaks_xqrs(
                ecg_signal,
                fs,
                channel_index=0
            )

            # 3. Load expert annotations
            reference_peaks = load_reference_peaks(
                record_id
            )

            print(
                "Expert beats:",
                len(reference_peaks)
            )

            row = {
                "record_id": record_id,
                "sampling_rate": fs,
                "expert_beats": len(reference_peaks),
                "adaptive_detected": len(adaptive_peaks),
                "xqrs_detected": len(xqrs_peaks),
                "error": ""
            }

            # 4. Evaluate both detectors
            for tolerance_ms in TOLERANCES_MS:

                tolerance_samples = int(
                    tolerance_ms * fs / 1000
                )

                adaptive_metrics = evaluate_peaks(
                    adaptive_peaks,
                    reference_peaks,
                    tolerance_samples
                )

                xqrs_metrics = evaluate_peaks(
                    xqrs_peaks,
                    reference_peaks,
                    tolerance_samples
                )

                # Save adaptive metrics
                for metric, value in adaptive_metrics.items():

                    row[
                        f"adaptive_{metric}_{tolerance_ms}ms"
                    ] = value

                # Save XQRS metrics
                for metric, value in xqrs_metrics.items():

                    row[
                        f"xqrs_{metric}_{tolerance_ms}ms"
                    ] = value

            results.append(row)

            print(
                "Adaptive F1 (150 ms):",
                round(row["adaptive_F1_150ms"], 4)
            )

            print(
                "XQRS F1 (150 ms):",
                round(row["xqrs_F1_150ms"], 4)
            )

        except Exception as error:

            print(
                f"Failed to process record {record_id}:",
                error
            )

            results.append({
                "record_id": record_id,
                "error": str(error)
            })

    # ==========================================
    # SAVE RESULTS TO CSV
    # ==========================================

    if not results:
        print("No results to save.")
        return

    fieldnames = list(results[0].keys())

    # Make sure every row has the same columns
    for row in results:

        for field in fieldnames:

            if field not in row:
                row[field] = ""

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n======================================")
    print("       BATCH EVALUATION COMPLETED")
    print("======================================")

    print("CSV saved to:")
    print(OUTPUT_FILE)

    # ==========================================
    # MACRO AVERAGE PERFORMANCE
    # ==========================================

    successful_results = [
        row for row in results
        if row.get("error", "") == ""
    ]

    if not successful_results:
        print("No records were successfully evaluated.")
        return

    print("\n========== MACRO AVERAGE ==========")

    for tolerance_ms in TOLERANCES_MS:

        print(f"\nTolerance: {tolerance_ms} ms")

        for detector in ["adaptive", "xqrs"]:

            print(f"\n{detector.upper()}")

            for metric in [
                "Precision",
                "Sensitivity",
                "F1"
            ]:

                column = (
                    f"{detector}_{metric}_{tolerance_ms}ms"
                )

                values = [
                    float(row[column])
                    for row in successful_results
                    if row.get(column, "") != ""
                ]

                if values:

                    average = np.mean(values)

                    print(
                        f"Average {metric}:",
                        round(average, 4)
                    )

    # ==========================================
    # IDENTIFY RECORDS WHERE ADAPTIVE IS WORSE
    # ==========================================

    print("\n========== RECORD COMPARISON ==========")

    differences = []

    for row in successful_results:

        adaptive_f1 = float(
            row["adaptive_F1_150ms"]
        )

        xqrs_f1 = float(
            row["xqrs_F1_150ms"]
        )

        difference = adaptive_f1 - xqrs_f1

        differences.append(
            (row["record_id"], difference)
        )

    worse_records = [
        (record_id, difference)
        for record_id, difference in differences
        if difference < 0
    ]

    if worse_records:

        print(
            "\nRecords where adaptive detector "
            "performs worse than XQRS:"
        )

        for record_id, difference in worse_records:

            print(
                record_id,
                "F1 difference:",
                round(difference, 4)
            )

    else:

        print(
            "\nAdaptive detector did not have a lower "
            "F1-score than XQRS on the evaluated records."
        )


if __name__ == "__main__":
    main()