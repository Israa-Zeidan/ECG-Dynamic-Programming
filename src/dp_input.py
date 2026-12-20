"""
dp_input.py  (Member 2)

Builds the single sequential feature-window CSV that the DP reads.

WHY THIS FILE EXISTS
--------------------
Member 1's per-record CSVs (results/adaptive_features_<id>.csv) contain the
RR/heart-rate features but NO time information (only `window_number`).
The DP itself does not need time, but evaluation and plots do.
We do NOT modify Member 1's code: we call the same functions
(detect_r_peaks_adaptive + extract_features) and recompute the window
boundaries with the same rule (non-overlapping windows of `window_size`
RR intervals), then check that the features equal Member 1's CSV values.

Window k (0-based) uses RR intervals [k*W, k*W+W), i.e. R-peaks
r_peaks[k*W] ... r_peaks[k*W+W].  So the window spans
start_sample = r_peaks[k*W]  to  end_sample = r_peaks[k*W+W].
"""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from src.ecg_loader import load_ecg_record
from src.peak_detection import detect_r_peaks_adaptive
from src.feature_extraction import extract_features

PROJECT_DIR = Path(__file__).resolve().parent.parent
DP_INPUT_DIR = PROJECT_DIR / "results" / "dp_input"
DP_INPUT_CSV = DP_INPUT_DIR / "ecg_feature_windows.csv"

FEATURE_COLUMNS = [
    "mean_rr", "std_rr", "mean_hr", "std_hr",
    "mean_successive_rr_difference",
]
WINDOW_SIZE = 10  # RR intervals per window (same as Member 1's pipeline)


def build_windows_for_record(record_id, window_size=WINDOW_SIZE, quiet=True):
    """Return a DataFrame with one row per window for ONE record."""
    sink = io.StringIO()
    ctx = contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()
    with ctx:
        ecg, fs, _ = load_ecg_record(record_id)
        r_peaks = np.asarray(detect_r_peaks_adaptive(ecg, fs, channel_index=0))
        features = extract_features(r_peaks, fs, window_size=window_size)

    rows = []
    for k, feat in enumerate(features):
        start_sample = int(r_peaks[k * window_size])
        end_sample = int(r_peaks[k * window_size + window_size])
        rows.append({
            "record_id": str(record_id),
            "window_index": k,                      # 0-based, chronological
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_time_s": start_sample / fs,
            "end_time_s": end_sample / fs,
            "sampling_rate": fs,
            **feat,
        })
    return pd.DataFrame(rows)


def build_dp_input(record_ids, out_csv=DP_INPUT_CSV, window_size=WINDOW_SIZE):
    """Build and save the combined DP input CSV for many records."""
    frames = []
    for rid in record_ids:
        frames.append(build_windows_for_record(rid, window_size))
    df = pd.concat(frames, ignore_index=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
