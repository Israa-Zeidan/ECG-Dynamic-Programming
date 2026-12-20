import sys
import numpy as np
import wfdb
import wfdb.processing
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ecg_loader import load_ecg_record

RECORD_ID = "208"
MATCH_TOLERANCE = 0.150  # seconds


# --------------------------------------------------
# 1. Find the local MIT-BIH record and its annotations
# --------------------------------------------------

project_root = PROJECT_ROOT

header_files = list(project_root.rglob(f"{RECORD_ID}.hea"))

if not header_files:
    raise FileNotFoundError(
        "Could not find record 208. Check that the MIT-BIH dataset "
        "is inside the proj2 folder."
    )

record_path = str(header_files[0].with_suffix(""))

annotation = wfdb.rdann(record_path, "atr")

# Keep only beat annotations (same general beat set as evaluation)
beat_symbols = {
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r",
    "F", "e", "j", "n", "E", "/", "f", "Q", "?"
}

expert_samples = []
expert_symbols = []

for sample, symbol in zip(annotation.sample, annotation.symbol):
    if symbol in beat_symbols:
        expert_samples.append(sample)
        expert_symbols.append(symbol)

expert_samples = np.array(expert_samples)
expert_symbols = np.array(expert_symbols)


# --------------------------------------------------
# 2. Load ECG signal and run XQRS
# --------------------------------------------------

ecg_signal, fs, channel_names = load_ecg_record(RECORD_ID)

# Use the first channel
if ecg_signal.ndim > 1:
    ecg_channel = ecg_signal[:, 0]
else:
    ecg_channel = ecg_signal

xqrs_peaks = wfdb.processing.xqrs_detect(
    sig=ecg_channel,
    fs=fs,
    learn=True,
    verbose=False
)

xqrs_peaks = np.array(xqrs_peaks)

tolerance_samples = int(MATCH_TOLERANCE * fs)


# --------------------------------------------------
# 3. Find missed expert beats
# --------------------------------------------------

missed = []

for sample, symbol in zip(expert_samples, expert_symbols):

    nearby = np.abs(xqrs_peaks - sample)

    if len(nearby) == 0 or np.min(nearby) > tolerance_samples:
        missed.append((sample, symbol))

print("\nMISSED BEATS IN RECORD 208")
print("=" * 60)

for sample, symbol in missed:
    time_sec = sample / fs

    # Find nearest XQRS detection for reference
    if len(xqrs_peaks) > 0:
        nearest_peak = xqrs_peaks[np.argmin(np.abs(xqrs_peaks - sample))]
        distance_ms = abs(nearest_peak - sample) / fs * 1000
    else:
        nearest_peak = None
        distance_ms = None

    print(
        f"Sample: {sample:6d} | "
        f"Time: {time_sec:8.3f} s | "
        f"Expert symbol: {symbol:>2} | "
        f"Nearest XQRS: {nearest_peak} | "
        f"Distance: {distance_ms:.1f} ms"
        if distance_ms is not None
        else f"Sample: {sample} | Time: {time_sec:.3f} s | Symbol: {symbol}"
    )


# --------------------------------------------------
# 4. Compare with nearby correctly detected beats
# --------------------------------------------------

print("\nNEARBY CORRECTLY DETECTED BEATS")
print("=" * 60)

for sample, symbol in missed[:12]:

    print(f"\nAround missed beat {sample} ({sample / fs:.3f} s):")

    window = int(2 * fs)

    nearby_experts = [
        (s, sym)
        for s, sym in zip(expert_samples, expert_symbols)
        if abs(s - sample) <= window
    ]

    for expert_sample, expert_symbol in nearby_experts:
        detected = (
            len(xqrs_peaks) > 0
            and np.min(np.abs(xqrs_peaks - expert_sample)) <= tolerance_samples
        )

        status = "DETECTED" if detected else "MISSED"

        print(
            f"  {expert_sample:6d} | "
            f"{expert_sample / fs:8.3f} s | "
            f"{expert_symbol:>2} | {status}"
        )

print("\nTotal missed beats:", len(missed))

