"""
dp_evaluation.py  (Member 2)

Rhythm-STATE classification metrics (NOT R-peak detection metrics -- those
are Member 1's batch_detector_evaluation.csv).  Pure NumPy, no sklearn.
"""
import numpy as np
import pandas as pd

from src.abnormality_scoring import NUM_STATES, STATE_NAMES


def confusion_matrix(y_true, y_pred, n_classes=NUM_STATES):
    """cm[i, j] = number of windows with true state i predicted as state j."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(cm):
    """Precision, recall (sensitivity), F1 and support per class."""
    rows = []
    for s in range(cm.shape[0]):
        tp = cm[s, s]
        fp = cm[:, s].sum() - tp
        fn = cm[s, :].sum() - tp
        support = cm[s, :].sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
            f1 = np.nan if support == 0 and (tp + fp) == 0 else 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        rows.append({"state_id": s, "state": STATE_NAMES[s],
                     "support": int(support), "TP": int(tp), "FP": int(fp),
                     "FN": int(fn), "precision": precision,
                     "recall_sensitivity": recall, "f1": f1})
    return pd.DataFrame(rows)


def summarize(y_true, y_pred):
    """Accuracy, macro-F1 (over classes that exist), confusion + per-class."""
    cm = confusion_matrix(y_true, y_pred)
    pc = per_class_metrics(cm)
    n = cm.sum()
    return {
        "n_windows": int(n),
        "accuracy": float(np.trace(cm) / n) if n else np.nan,
        "macro_f1": float(np.nanmean(pc["f1"])) if n else np.nan,
        "confusion": cm,
        "per_class": pc,
    }


def count_state_changes(states):
    """Number of times consecutive windows differ (smoothness measure)."""
    s = np.asarray(states)
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
