"""
visualization.py  (Member 2)  -- matplotlib figures for the DP results.
Uses the non-interactive 'Agg' backend so it works on any machine (files).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.abnormality_scoring import (
    NORMAL, TACHYCARDIA, BRADYCARDIA, STATE_NAMES, STATE_SHORT)

STATE_COLORS = {NORMAL: "#4caf50", TACHYCARDIA: "#e53935",
                BRADYCARDIA: "#1e88e5"}


def _state_strip(ax, t0, t1, states, label):
    """Colour band: one rectangle per window."""
    for a, b, s in zip(t0, t1, states):
        if s < 0:
            continue
        ax.axvspan(a, b, color=STATE_COLORS[int(s)], alpha=0.85, lw=0)
    ax.set_yticks([]); ax.set_ylabel(label, rotation=0, ha="right",
                                     va="center", fontsize=9)


def plot_record_states(rec_df, out_path, params=None):
    """
    Heart rate per window + coloured bands for DP / threshold baseline /
    expert-derived reference (reference column optional).
    """
    t0 = rec_df["start_time_s"].to_numpy() / 60.0
    t1 = rec_df["end_time_s"].to_numpy() / 60.0
    mid = (t0 + t1) / 2
    has_ref = "ref_state_id" in rec_df.columns
    rows = 4 if has_ref else 3
    fig, axes = plt.subplots(
        rows, 1, figsize=(11, 5.5), sharex=True,
        gridspec_kw={"height_ratios": [3] + [0.6] * (rows - 1)})

    ax = axes[0]
    ax.plot(mid, rec_df["heart_rate_used_bpm"], "k.-", lw=0.8, ms=3)
    if params is not None:
        ax.axhline(params.normal_low_bpm, color="gray", ls="--", lw=0.8)
        ax.axhline(params.normal_high_bpm, color="gray", ls="--", lw=0.8)
    ax.set_ylabel("Window heart rate (bpm)")
    ax.set_title(f"Record {rec_df['record_id'].iloc[0]} - DP rhythm states")

    _state_strip(axes[1], t0, t1, rec_df["predicted_state_id"], "DP")
    _state_strip(axes[2], t0, t1, rec_df["baseline_state_id"], "Threshold\n(no DP)")
    if has_ref:
        _state_strip(axes[3], t0, t1, rec_df["ref_state_id"], "Reference\n(expert beats)")
    axes[-1].set_xlabel("Time (minutes)")

    handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[s])
               for s in (NORMAL, TACHYCARDIA, BRADYCARDIA)]
    ax.legend(handles, [STATE_NAMES[s] for s in (NORMAL, TACHYCARDIA, BRADYCARDIA)],
              loc="upper right", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(cm, out_path, title="Confusion matrix"):
    """Counts + row-normalised percentages (row = reference state)."""
    cm = np.asarray(cm)
    names = [STATE_SHORT[s] + " " + STATE_NAMES[s].replace("Suspected ", "")
             for s in range(cm.shape[0])]
    row_sum = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sum, out=np.zeros(cm.shape), where=row_sum > 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j] * 100:.1f}%", ha="center",
                    va="center", color="white" if pct[i, j] > 0.5 else "black",
                    fontsize=9)
    ax.set_xticks(range(cm.shape[1])); ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_yticks(range(cm.shape[0])); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Reference")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_dp_table(hr_bpm, D, path, out_path, title="DP table (small example)"):
    """Heat-map of D[t, s] with the optimal path outlined."""
    T, S = D.shape
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * T + 2), 3.2))
    im = ax.imshow(D.T, cmap="YlOrRd", aspect="auto")
    for t in range(T):
        for s in range(S):
            ax.text(t, s, f"{D[t, s]:.1f}", ha="center", va="center", fontsize=8)
        ax.add_patch(plt.Rectangle((t - 0.5, path[t] - 0.5), 1, 1, fill=False,
                                   ec="black", lw=2.2))
    ax.set_yticks(range(S)); ax.set_yticklabels([STATE_NAMES[s] for s in range(S)], fontsize=8)
    ax.set_xticks(range(T))
    ax.set_xticklabels([f"{h:.0f}" if np.isfinite(h) else "n/a" for h in hr_bpm], fontsize=8)
    ax.set_xlabel("Window heart rate (bpm), left to right = time")
    ax.set_title(title + "  (black boxes = optimal path)", fontsize=10)
    fig.colorbar(im, ax=ax, label="D[t, s]")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_parameter_study(study_df, out_path):
    """Accuracy and number of state changes versus the switch penalty."""
    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    for sigma, g in study_df.groupby("sigma_bpm"):
        ax1.plot(g["switch_penalty"], g["accuracy"], "o-", label=f"accuracy, sigma={sigma:g}")
    ax1.set_xlabel("switch_penalty (lambda)"); ax1.set_ylabel("Accuracy vs reference")
    ax2 = ax1.twinx()
    g = study_df[study_df["sigma_bpm"] == study_df["sigma_bpm"].iloc[0]]
    ax2.plot(g["switch_penalty"], g["state_changes"], "k--s", label="state changes")
    ax2.set_ylabel("Number of state changes (all records)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax1.set_title("Smoothing vs agreement with window reference", fontsize=10)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
