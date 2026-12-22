"""
dp_algorithm.py  (Member 2)

Viterbi-style Dynamic Programming for rhythm-state sequences.

PROBLEM
    Input : T consecutive feature windows of ONE ECG record.
    Output: one state per window (0=Normal, 1=Tachy, 2=Brady) such that the
            TOTAL cost  =  sum_t obs[t, s_t]  +  sum_t trans[s_{t-1}, s_t]
            is minimal.

SUB-PROBLEM
    D[t, s] = minimum cost of any state sequence for windows 0..t that ENDS
              in state s at window t.

BASE CASE (t = 0)
    D[0, s] = init[s] + obs[0, s]          (init = 0 for all states by default)

RECURRENCE (t >= 1)
    D[t, s] = obs[t, s] + min over p of ( D[t-1, p] + trans[p, s] )
    B[t, s] = the p that achieved the minimum   (back-pointer)

ANSWER
    best final state = argmin_s D[T-1, s]; follow B backwards (backtracking.py).

COMPLEXITY
    Time  O(T * S^2)   (S = 3 states, so effectively O(T))
    Space O(T * S)     (tables D and B; D could be reduced to O(S) if we only
                        needed the cost, but B is needed for backtracking)

This file deliberately knows NOTHING about expert annotations.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from src import visualization as viz
from main import config as cfg

from src.abnormality_scoring import (
    NUM_STATES, STATE_NAMES, DPParams,
    window_heart_rate, observation_costs, transition_costs, threshold_baseline,
)
from src.backtracking import backtrack


def viterbi_tables(obs, trans, init=None):
    """
    Fill the DP table bottom-up.

    Parameters
        obs   : (T, S) observation costs
        trans : (S, S) transition costs, trans[p, s] = cost of p -> s
        init  : (S,)   cost of starting in each state (default zeros)

    Returns
        D : (T, S) cumulative minimum costs
        B : (T, S) back-pointers (B[0] is unused and set to -1)
    """
    obs = np.asarray(obs, dtype=float)
    trans = np.asarray(trans, dtype=float)

    if obs.ndim != 2 or obs.shape[0] == 0:
        raise ValueError("obs must be a non-empty (T, S) array")
    T, S = obs.shape
    if trans.shape != (S, S):
        raise ValueError(f"trans must be ({S}, {S}), got {trans.shape}")
    if not (np.isfinite(obs).all() and np.isfinite(trans).all()):
        raise ValueError("Costs must be finite (no NaN / inf)")
    init = np.zeros(S) if init is None else np.asarray(init, dtype=float)

    D = np.zeros((T, S))
    B = np.full((T, S), -1, dtype=int)

    # Base case
    D[0] = init + obs[0]

    # Recurrence (bottom-up over time)
    for t in range(1, T):
        for s in range(S):
            candidates = D[t - 1] + trans[:, s]      # cost via each p
            p_best = int(np.argmin(candidates))      # ties -> lowest state id
            D[t, s] = obs[t, s] + candidates[p_best]
            B[t, s] = p_best
    return D, B


def viterbi(obs, trans, init=None):
    """Run the DP and backtrack.  Returns (path, total_cost, D, B)."""
    D, B = viterbi_tables(obs, trans, init)
    path = backtrack(D, B)
    return path, float(D[-1, path[-1]]), D, B


def classify_record(features, params=None):
    """
    Classify ONE record's windows (already in chronological order).
    Returns (path, baseline_path, hr_bpm, D, B).
    """
    params = params or DPParams()
    hr = window_heart_rate(features, params)
    obs = observation_costs(hr, params)
    trans = transition_costs(params)
    path, _, D, B = viterbi(obs, trans)
    return path, threshold_baseline(obs), hr, D, B


def classify_all_records(df, params=None,generate_plots=True):
    """
    Run the DP on every record in the combined DP-input DataFrame.

    Each record is decoded INDEPENDENTLY (a new DP per record_id), so states
    never leak from one patient to the next.  Windows are checked to be
    chronological (window_index strictly increasing, no gaps).

    Returns a copy of `df` with extra columns:
        heart_rate_used_bpm, predicted_state_id, predicted_state,
        baseline_state_id, baseline_state
    """
    params = params or DPParams()
    params.validate()
    required = {"record_id", "window_index"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DP input is missing columns: {sorted(missing)}")

    if len(df) == 0:
        raise ValueError("DP input has no windows (empty table).")
    
    pieces = []
    for record_id, group in df.groupby("record_id", sort=False):
        group = group.sort_values("window_index").copy()
        idx = group["window_index"].to_numpy()
        if not np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
            raise ValueError(
                f"Record {record_id}: window_index is not consecutive")

        path, baseline, hr, D, B = classify_record(group, params)

        # Generate the DP table visualization for this record
        if generate_plots:
            dp_tables_dir = cfg.DP_FIGURES_DIR / "dp_tables_by_record"
            dp_tables_dir.mkdir(parents=True, exist_ok=True)

            n_show = min(15, len(hr))   # whole record = unreadable strip
            viz.plot_dp_table(
                hr[:n_show], D[:n_show], path[:n_show],
                dp_tables_dir / f"dp_table_record_{record_id}.png",
                title=f"DP Table - Record {record_id} (first {n_show} windows)"
            )

        group["heart_rate_used_bpm"] = hr
        group["predicted_state_id"] = path
        group["predicted_state"] = [STATE_NAMES[s] for s in path]
        group["baseline_state_id"] = baseline
        group["baseline_state"] = [STATE_NAMES[s] for s in baseline]
        pieces.append(group)

    return pd.concat(pieces, ignore_index=True)
