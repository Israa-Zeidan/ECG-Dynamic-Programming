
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

ecg_signal = record.p_signal[:, 0]
fs = record.fs

print("ECG loaded successfully!")


# ==========================================
# 3. PREPROCESS ECG
# ==========================================

# High-pass filter
b_high, a_high = butter(
    4, 0.5, btype="highpass", fs=fs
)

highpass_ecg = filtfilt(b_high, a_high, ecg_signal)

# Low-pass filter
b_low, a_low = butter(
    4, 40, btype="lowpass", fs=fs
)

filtered_ecg = filtfilt(b_low, a_low, highpass_ecg)


# ==========================================
# 4. DETECT R-PEAKS
# ==========================================

# Minimum distance between peaks: 0.25 seconds
minimum_distance = int(0.25 * fs)

# Find prominent peaks
peaks, properties = find_peaks(
    filtered_ecg,
    distance=minimum_distance,
    prominence=0.5
)

print("R-peak detection completed!")
print("Total detected peaks:", len(peaks))


# ==========================================
# 5. PLOT DETECTED R-PEAKS
# ==========================================

duration = 10
samples = int(duration * fs)

time = np.arange(samples) / fs

# Keep peaks within first 10 seconds
visible_peaks = peaks[peaks < samples]

plt.figure(figsize=(14, 6))

plt.plot(
    time,
    filtered_ecg[:samples],
    label="Filtered ECG"
)

plt.plot(
    visible_peaks / fs,
    filtered_ecg[visible_peaks],
    "ro",
    label="Detected R-peaks"
)

plt.title("R-Peak Detection - MLII")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 6. DISPLAY FIRST DETECTED PEAKS
# ==========================================

print("\nFirst 10 detected R-peaks:")

for i, peak in enumerate(peaks[:10]):
    print(
        "Peak:", i + 1,
        "| Sample:", peak,
        "| Time:", round(peak / fs, 3), "seconds"
    )
