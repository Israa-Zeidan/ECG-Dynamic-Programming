"""
reference_labels.py  (Member 2)  -- EVALUATION ONLY, never used by the DP.

WHAT THE REFERENCE IS (and is not)
    MIT-BIH expert annotations give, for every heartbeat, its sample position
    and a beat type.  They do NOT contain "tachycardia / bradycardia" labels
    (the rhythm annotations are things like (N, (AFIB, (VT ...).
    So a reference for our three states has to be DERIVED:

      for each DP window [start_sample, end_sample]
        1. take the EXPERT beats (beat symbols only) inside the window,
        2. compute their mean heart rate = 60 / mean(expert RR),
        3. map it with the usual adult thresholds:
              < 60 bpm  -> bradycardia, 60-100 -> normal, > 100 -> tachycardia.

    Consequences (state them honestly in the report):
      * It is a simplified HEART-RATE-CATEGORY reference, not clinician-
        labelled rhythm episodes.
      * It is computed from the expert beats, NOT from our detected R-peaks,
        so it is independent of R-peak detection errors -- the evaluation
        therefore measures how well "detected peaks -> features -> DP"
        reproduces the heart-rate category of the true beats.
      * It uses the same 60/100 thresholds as the DP, so it is NOT an
        independent clinical truth.  It tests robustness, not diagnosis.

    Ambiguous windows are flagged, not deleted:
      * `ref_mixed`      : fewer than 80 % of the expert RR intervals in the
                           window fall in the dominant category.
      * `ref_borderline` : reference rate within 5 bpm of 60 or 100.
      * `ref_state_id = -1` : fewer than 3 expert beats -> no label.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from src.abnormality_scoring import NORMAL, TACHYCARDIA, BRADYCARDIA

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Same beat-symbol list as Member 1's batch_evaluate_detectors.py
BEAT_SYMBOLS = {
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j",
    "n", "E", "/", "f", "Q", "?",
}


def hr_to_state(hr, low=60.0, high=100.0):
    """Vectorised heart-rate -> state id."""
    hr = np.asarray(hr, dtype=float)
    out = np.full(hr.shape, NORMAL, dtype=int)
    out[hr > high] = TACHYCARDIA
    out[hr < low] = BRADYCARDIA
    return out


def load_expert_beats(record_id, dataset_dir=DATASET_DIR):
    """Sample indices of expert-annotated beats (beat symbols only)."""
    ann = wfdb.rdann(str(Path(dataset_dir) / str(record_id)), "atr")
    keep = np.array([s in BEAT_SYMBOLS for s in ann.symbol])
    return np.asarray(ann.sample)[keep]


def reference_for_record(windows, record_id, dataset_dir=DATASET_DIR,
                         low=60.0, high=100.0, min_beats=3,
                         mixed_purity=0.8, border_margin=5.0):
    """Reference columns for the windows of ONE record (same row order)."""
    beats = np.sort(load_expert_beats(record_id, dataset_dir))
    fs = float(windows["sampling_rate"].iloc[0])

    n_beats, ref_hr, ref_state, mixed, border = [], [], [], [], []
    for start, end in zip(windows["start_sample"], windows["end_sample"]):
        lo_i = np.searchsorted(beats, start, side="left")
        hi_i = np.searchsorted(beats, end, side="right")
        b = beats[lo_i:hi_i]
        n_beats.append(len(b))
        if len(b) < min_beats:
            ref_hr.append(np.nan); ref_state.append(-1)
            mixed.append(False); border.append(False)
            continue
        rr = np.diff(b) / fs
        hr = 60.0 / rr.mean()
        state = int(hr_to_state(hr, low, high))
        inst = hr_to_state(60.0 / rr, low, high)
        purity = np.mean(inst == state)
        ref_hr.append(hr); ref_state.append(state)
        mixed.append(bool(purity < mixed_purity))
        border.append(bool(abs(hr - low) < border_margin
                           or abs(hr - high) < border_margin))

    return pd.DataFrame({
        "record_id": windows["record_id"].to_numpy(),
        "window_index": windows["window_index"].to_numpy(),
        "ref_n_expert_beats": n_beats,
        "ref_heart_rate_bpm": ref_hr,
        "ref_state_id": ref_state,
        "ref_mixed": mixed,
        "ref_borderline": border,
    })


def build_reference(dp_input_df, dataset_dir=DATASET_DIR, **kw):
    """Reference table for every record in the DP-input DataFrame."""
    parts = []
    for rid, g in dp_input_df.groupby("record_id", sort=False):
        parts.append(reference_for_record(g.sort_values("window_index"),
                                          rid, dataset_dir, **kw))
    return pd.concat(parts, ignore_index=True)
