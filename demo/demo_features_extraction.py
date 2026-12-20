
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from pathlib import Path

# ==========================================
# 1. FOLDER SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# ==========================================
# 2. LOAD ECG
# ==========================================

record = wfdb.rdrecord(str(DATASET_DIR / "100"))

ecg = record.p_signal[:, 0]
fs = record.fs

print("ECG loaded successfully!")
print("Sampling frequency:", fs, "Hz")
print("Selected channel: MLII")


# ==========================================
# 3. PREPROCESS ECG
# ==========================================

# High-pass filter: remove baseline wander
b_high, a_high = butter(
    4, 0.5, btype="highpass", fs=fs
)

highpass_ecg = filtfilt(b_high, a_high, ecg)

# Low-pass filter: reduce high-frequency noise
b_low, a_low = butter(
    4, 40, btype="lowpass", fs=fs
)

filtered_ecg = filtfilt(b_low, a_low, highpass_ecg)

print("ECG preprocessing completed!")


# ==========================================
# 4. DETECT R-PEAKS
# ==========================================

peaks, _ = find_peaks(
    filtered_ecg,
    distance=int(0.25 * fs),
    prominence=0.5
)

print("Detected R-peaks:", len(peaks))


# ==========================================
# 5. CALCULATE RR INTERVALS
# ==========================================

rr_intervals = np.diff(peaks) / fs

print("RR intervals:", len(rr_intervals))


# ==========================================
# 6. CALCULATE INSTANTANEOUS HEART RATE
# ==========================================

heart_rates = 60 / rr_intervals

print("Heart rate values:", len(heart_rates))


# ==========================================
# 7. WINDOW-BASED FEATURE EXTRACTION
# ==========================================

window_size = 10

window_features = []

for start in range(0, len(rr_intervals), window_size):

    rr_window = rr_intervals[start:start + window_size]

    # Skip incomplete windows
    if len(rr_window) < window_size:
        continue

    hr_window = 60 / rr_window

    # Calculate successive RR differences
    rr_differences = np.diff(rr_window)

    features = {
        "window": len(window_features) + 1,
        "mean_rr": np.mean(rr_window),
        "std_rr": np.std(rr_window),
        "mean_hr": np.mean(hr_window),
        "std_hr": np.std(hr_window),
        "mean_successive_rr_difference":
            np.mean(np.abs(rr_differences))
    }

    window_features.append(features)


# ==========================================
# 8. DISPLAY WINDOW FEATURES
# ==========================================

print("\nWINDOW FEATURE EXTRACTION")
print("-------------------------")

print("Window size:", window_size, "RR intervals")
print("Total complete windows:", len(window_features))

print("\nFirst 5 windows:")

for feature in window_features[:5]:

    print(
        f"\nWindow {feature['window']}"
    )

    print(
        "Mean RR:",
        round(feature["mean_rr"], 4), "seconds"
    )

    print(
        "RR standard deviation:",
        round(feature["std_rr"], 4), "seconds"
    )

    print(
        "Mean HR:",
        round(feature["mean_hr"], 2), "BPM"
    )

    print(
        "HR standard deviation:",
        round(feature["std_hr"], 2), "BPM"
    )

    print(
        "Mean successive RR difference:",
        round(feature["mean_successive_rr_difference"], 4)
    )


# ==========================================
# 9. DISPLAY OVERALL SUMMARY
# ==========================================

print("\nOVERALL SUMMARY")
print("-------------------------")

print("Average RR:", round(np.mean(rr_intervals), 4), "seconds")
print("Average HR:", round(np.mean(heart_rates), 2), "BPM")

print(
    "Average RR variability:",
    round(np.std(rr_intervals), 4), "seconds"
)


# ==========================================
# 10. VISUALIZE FEATURES
# ==========================================

plt.figure(figsize=(14, 10))

# RR intervals
plt.subplot(3, 1, 1)
plt.plot(rr_intervals)
plt.title("RR Intervals")
plt.ylabel("RR (seconds)")
plt.grid(True)

# Instantaneous heart rate
plt.subplot(3, 1, 2)
plt.plot(heart_rates)
plt.title("Instantaneous Heart Rate")
plt.ylabel("HR (BPM)")
plt.grid(True)

# Window-based RR variability
window_numbers = [
    feature["window"] for feature in window_features
]

rr_std_values = [
    feature["std_rr"] for feature in window_features
]

plt.subplot(3, 1, 3)
plt.plot(window_numbers, rr_std_values, marker="o")
plt.title("RR Variability Across Windows")
plt.xlabel("Window Number")
plt.ylabel("RR Standard Deviation (seconds)")
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 11. COMPLETION
# ==========================================

print("\nAll feature extraction steps completed!")
