
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Locate the dataset folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Load ECG record 100
record = wfdb.rdrecord(str(DATASET_DIR / "100"))

# Extract signal information
ecg_signal = record.p_signal
sampling_frequency = record.fs
channel_names = record.sig_name

print("ECG loaded successfully!")
print("Sampling frequency:", sampling_frequency, "Hz")
print("Number of channels:", record.n_sig)
print("Channel names:", channel_names)
print("Number of samples:", len(ecg_signal))

# Display the first 10 seconds
duration = 10
number_of_samples = int(duration * sampling_frequency)

time = np.arange(number_of_samples) / sampling_frequency

# Plot both ECG channels
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

for i in range(2):
    axes[i].plot(time, ecg_signal[:number_of_samples, i])
    axes[i].set_title(f"ECG Channel: {channel_names[i]}")
    axes[i].set_ylabel("Amplitude (mV)")
    axes[i].grid(True)

axes[1].set_xlabel("Time (seconds)")

plt.tight_layout()
plt.show()
