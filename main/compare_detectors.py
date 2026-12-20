import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ecg_loader import load_ecg_record

from src.peak_detection import (
    detect_r_peaks_adaptive,
    detect_r_peaks_xqrs
)


record_id = "228"

ecg_signal, fs, channel_names = load_ecg_record(
    record_id
)

# Both detectors use the same original ECG channel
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

print("\n========== COMPARISON ==========")

print("Record:", record_id)

print(
    "Adaptive detector:",
    len(adaptive_peaks)
)

print(
    "WFDB XQRS:",
    len(xqrs_peaks)
)
