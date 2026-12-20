
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from pathlib import Path


# ==========================================
# 1. FOLDER SETTINGS
# ==========================================

RECORD_ID = "100"

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Load record 100
record = wfdb.rdrecord(str(DATASET_DIR / RECORD_ID))

# Sampling frequency
fs = record.fs

# Select first channel (MLII)
ecg = record.p_signal[:, 0]

print("ECG record loaded successfully!")
print("Record:", RECORD_ID)
print("Sampling frequency:", fs, "Hz")
print("Channel:", record.sig_name[0])
print("Number of samples:", len(ecg))


# ==========================================
# 2. HIGH-PASS FILTER
# ==========================================

# Remove baseline wander
b, a = butter(
    4,
    0.5,
    btype="highpass",
    fs=fs
)

high_pass_filtered = filtfilt(b, a, ecg)


# ==========================================
# 3. LOW-PASS FILTER
# ==========================================

# Remove high-frequency noise
b, a = butter(
    4,
    40,
    btype="lowpass",
    fs=fs
)

filtered_ecg = filtfilt(
    b,
    a,
    high_pass_filtered
)


# ==========================================
# 4. DISPLAY FIRST 10 SECONDS
# ==========================================

duration = 10
number_of_samples = int(duration * fs)

time = np.arange(number_of_samples) / fs

original_segment = ecg[:number_of_samples]
high_pass_segment = high_pass_filtered[:number_of_samples]
filtered_segment = filtered_ecg[:number_of_samples]


# ==========================================
# 5. PLOT RESULTS
# ==========================================

plt.figure(figsize=(14, 9))

# Original ECG
plt.subplot(3, 1, 1)
plt.plot(time, original_segment)
plt.title("Original ECG Signal - Record 100")
plt.ylabel("Amplitude")
plt.grid(True)

# After high-pass filter
plt.subplot(3, 1, 2)
plt.plot(time, high_pass_segment)
plt.title("After High-Pass Filtering (0.5 Hz)")
plt.ylabel("Amplitude")
plt.grid(True)

# After high-pass and low-pass filters
plt.subplot(3, 1, 3)
plt.plot(time, filtered_segment)
plt.title("After High-Pass and Low-Pass Filtering (0.5 - 40 Hz)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 6. FINAL INFORMATION
# ==========================================

print("\nECG preprocessing completed successfully!")
print("Original samples:", len(ecg))
print("Filtered samples:", len(filtered_ecg))
print("Filter range: 0.5 - 40 Hz")
print("Displayed duration:", duration, "seconds")
