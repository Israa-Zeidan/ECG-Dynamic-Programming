
import wfdb
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from pathlib import Path

# ==========================================
# 1. FOLDER SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

RECORD_ID = "100"

# ==========================================
# 2. LOAD ECG
# ==========================================

record = wfdb.rdrecord(str(DATASET_DIR / RECORD_ID))
ecg = record.p_signal[:, 0]
fs = record.fs

# ==========================================
# 3. PREPROCESS ECG
# ==========================================

b, a = butter(4, 0.5, btype="highpass", fs=fs)
highpass_ecg = filtfilt(b, a, ecg)

b, a = butter(4, 40, btype="lowpass", fs=fs)
filtered_ecg = filtfilt(b, a, highpass_ecg)

# ==========================================
# 4. DETECT R-PEAKS
# ==========================================

detected_peaks, _ = find_peaks(
    filtered_ecg,
    distance=int(0.25 * fs),
    prominence=0.5
)

# ==========================================
# 5. LOAD EXPERT ANNOTATIONS
# ==========================================

annotations = wfdb.rdann(str(DATASET_DIR / RECORD_ID), "atr")

# Exclude rhythm markers such as "+"
reference_peaks = np.array([
    sample
    for sample, symbol in zip(
        annotations.sample, annotations.symbol
    )
    if symbol != "+"
])

# ==========================================
# 6. COMPARE DETECTED AND REFERENCE PEAKS
# ==========================================

tolerance = int(0.1 * fs)  # 100 milliseconds

i = 0
j = 0

true_positives = 0
false_positives = 0
false_negatives = 0
timing_errors = []

while i < len(detected_peaks) and j < len(reference_peaks):

    difference = detected_peaks[i] - reference_peaks[j]

    if abs(difference) <= tolerance:
        true_positives += 1
        timing_errors.append(abs(difference))
        i += 1
        j += 1

    elif difference < -tolerance:
        false_positives += 1
        i += 1

    else:
        false_negatives += 1
        j += 1

false_positives += len(detected_peaks) - i
false_negatives += len(reference_peaks) - j

# ==========================================
# 7. CALCULATE PERFORMANCE
# ==========================================

precision = (
    true_positives / len(detected_peaks)
    if len(detected_peaks) else 0
)

sensitivity = (
    true_positives / len(reference_peaks)
    if len(reference_peaks) else 0
)

f1_score = (
    2 * precision * sensitivity / (precision + sensitivity)
    if precision + sensitivity else 0
)

mean_error = (
    np.mean(timing_errors) / fs * 1000
    if timing_errors else 0
)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nR-PEAK DETECTION EVALUATION")
print("---------------------------")
print("Record:", RECORD_ID)
print("Reference beats:", len(reference_peaks))
print("Detected peaks:", len(detected_peaks))
print("True positives:", true_positives)
print("False positives:", false_positives)
print("False negatives:", false_negatives)
print("Tolerance: 100 ms")

print("\nPerformance:")
print("Precision:", round(precision * 100, 2), "%")
print("Sensitivity:", round(sensitivity * 100, 2), "%")
print("F1-score:", round(f1_score * 100, 2), "%")
print("Mean timing error:", round(mean_error, 2), "ms")
