import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import wfdb

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.ecg_loader import load_ecg_record, DATASET_DIR
from src.peak_detection import detect_r_peaks_xqrs


# Records with the most important XQRS errors
RECORDS = ["207", "108", "208"]

OUTPUT_DIR = PROJECT_DIR / "results" / "xqrs_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Same beat symbols used in evaluate_detectors.py
BEAT_SYMBOLS = {
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r",
    "F", "e", "j", "n", "E", "/", "f", "Q", "?"
}


def get_channel(signal, channel_index=0):
    signal = np.asarray(signal)

    if signal.ndim == 2:
        return signal[:, channel_index]

    return signal


def load_expert_peaks(record_name):
    annotation_path = str(DATASET_DIR / record_name)

    annotations = wfdb.rdann(annotation_path, "atr")

    expert_peaks = np.asarray(
        [
            sample
            for sample, symbol in zip(
                annotations.sample,
                annotations.symbol
            )
            if symbol in BEAT_SYMBOLS
        ],
        dtype=int
    )

    return expert_peaks


def match_peaks(detected_peaks, expert_peaks, tolerance):
    """
    Match detected peaks to expert annotations one-to-one.

    Returns:
        matched_pairs
        false_positives
        missed_beats
    """

    detected_peaks = np.sort(np.asarray(detected_peaks, dtype=int))
    expert_peaks = np.sort(np.asarray(expert_peaks, dtype=int))

    matched_pairs = []

    false_positives = []
    missed_beats = []

    i = 0
    j = 0

    while i < len(detected_peaks) and j < len(expert_peaks):

        detected = detected_peaks[i]
        expert = expert_peaks[j]

        difference = detected - expert

        if abs(difference) <= tolerance:

            matched_pairs.append((detected, expert))

            i += 1
            j += 1

        elif detected < expert - tolerance:

            false_positives.append(detected)

            i += 1

        else:

            missed_beats.append(expert)

            j += 1

    # Remaining detections are false positives
    while i < len(detected_peaks):

        false_positives.append(detected_peaks[i])

        i += 1

    # Remaining expert annotations are missed beats
    while j < len(expert_peaks):

        missed_beats.append(expert_peaks[j])

        j += 1

    return (
        matched_pairs,
        np.asarray(false_positives, dtype=int),
        np.asarray(missed_beats, dtype=int)
    )


def plot_error_events(
    record_name,
    ecg_channel,
    sampling_rate,
    detected_peaks,
    expert_peaks,
    error_peaks,
    error_type,
    max_plots=12
):
    """
    Plot ECG segments around false positives or missed beats.
    """

    if len(error_peaks) == 0:

        print(f"No {error_type} to plot.")

        return

    selected_errors = error_peaks[:max_plots]

    fig, axes = plt.subplots(
        len(selected_errors),
        1,
        figsize=(14, max(4, 2.5 * len(selected_errors))),
        constrained_layout=True
    )

    if len(selected_errors) == 1:
        axes = [axes]

    window = int(0.5 * sampling_rate)

    for ax, error_peak in zip(axes, selected_errors):

        start = max(0, error_peak - window)

        end = min(
            len(ecg_channel),
            error_peak + window
        )

        time = np.arange(start, end) / sampling_rate

        ax.plot(
            time,
            ecg_channel[start:end],
            label="Raw ECG"
        )

        # Expert annotations in this segment
        nearby_expert = expert_peaks[
            (expert_peaks >= start) &
            (expert_peaks < end)
        ]

        for peak in nearby_expert:

            ax.axvline(
                peak / sampling_rate,
                color="green",
                linestyle="--",
                alpha=0.8,
                label="Expert annotation"
            )

        # XQRS detections in this segment
        nearby_detected = detected_peaks[
            (detected_peaks >= start) &
            (detected_peaks < end)
        ]

        for peak in nearby_detected:

            ax.axvline(
                peak / sampling_rate,
                color="red",
                linestyle=":",
                alpha=0.8,
                label="XQRS detection"
            )

        ax.set_title(
            f"{error_type} at {error_peak / sampling_rate:.3f} seconds "
            f"(sample {error_peak})"
        )

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("ECG amplitude")

        # Avoid repeated labels in legend
        handles, labels = ax.get_legend_handles_labels()

        unique_labels = dict(zip(labels, handles))

        ax.legend(
            unique_labels.values(),
            unique_labels.keys(),
            fontsize="small"
        )

    output_path = OUTPUT_DIR / (
        f"record_{record_name}_{error_type}.png"
    )

    fig.savefig(output_path, dpi=160)

    plt.close(fig)

    print(f"Saved plot: {output_path}")


def diagnose_record(record_name):

    print("\n" + "=" * 55)
    print(f"DIAGNOSING RECORD {record_name}")
    print("=" * 55)

    loaded = load_ecg_record(record_name)

    if isinstance(loaded, dict):

        signal = loaded.get(
            "signal",
            loaded.get("ecg")
        )

        sampling_rate = loaded.get(
            "sampling_rate",
            loaded.get("fs")
        )

    else:

        signal, sampling_rate, *_ = loaded

    signal = np.asarray(signal)

    channel_index = 0

    ecg_channel = get_channel(
        signal,
        channel_index
    )

    # Detect R-peaks using WFDB XQRS
    detected_peaks = detect_r_peaks_xqrs(
        signal,
        sampling_rate,
        channel_index
    )

    detected_peaks = np.asarray(
        detected_peaks,
        dtype=int
    )

    # Load expert annotations
    expert_peaks = load_expert_peaks(record_name)

    # Same tolerance used in batch evaluation
    tolerance = int(0.150 * sampling_rate)

    # Compare XQRS detections against expert annotations
    matched_pairs, false_positives, missed_beats = match_peaks(
        detected_peaks,
        expert_peaks,
        tolerance
    )

    TP = len(matched_pairs)
    FP = len(false_positives)
    FN = len(missed_beats)

    precision = TP / (TP + FP) if TP + FP > 0 else 0

    sensitivity = TP / (TP + FN) if TP + FN > 0 else 0

    f1_score = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0
    )

    print(f"Sampling rate: {sampling_rate} Hz")

    print(f"Expert beats: {len(expert_peaks)}")
    print(f"XQRS detections: {len(detected_peaks)}")

    print(f"\nTP: {TP}")
    print(f"FP: {FP}")
    print(f"FN: {FN}")

    print(f"Precision: {precision:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"F1-score: {f1_score:.4f}")

    print("\nFirst 20 false positives:")

    for peak in false_positives[:20]:

        print(
            f"Sample {peak} | "
            f"Time {peak / sampling_rate:.3f} seconds"
        )

    print("\nFirst 20 missed beats:")

    for peak in missed_beats[:20]:

        print(
            f"Sample {peak} | "
            f"Time {peak / sampling_rate:.3f} seconds"
        )

    # Plot false positives
    plot_error_events(
        record_name,
        ecg_channel,
        sampling_rate,
        detected_peaks,
        expert_peaks,
        false_positives,
        "false_positives"
    )

    # Plot missed beats
    plot_error_events(
        record_name,
        ecg_channel,
        sampling_rate,
        detected_peaks,
        expert_peaks,
        missed_beats,
        "missed_beats"
    )


if __name__ == "__main__":

    for record in RECORDS:

        try:

            diagnose_record(record)

        except Exception as exc:

            print(f"\nFAILED for record {record}: {exc}")

            raise