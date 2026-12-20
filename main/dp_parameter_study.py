"""
dp_parameter_study.py  (Member 2) -- "comparison of results with different
parameters".  Sweeps switch_penalty (lambda) and sigma_bpm and reports
agreement with the window reference, plus the number of state changes.
lambda = 0 is exactly the no-DP threshold baseline.

Records are split in two halves (alternate records) so you can see that the
trend is the same on both halves.  This is a SENSITIVITY study, not training:
the DP has no learned parameters.
"""
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from main import config as cfg
from main.run_dp import load_dp_input
from src.abnormality_scoring import DPParams
from src.dp_algorithm import classify_all_records
from src.dp_evaluation import summarize, count_state_changes
from src.reference_labels import build_reference
from src import visualization as viz

LAMBDAS = [0, 0.5, 1, 2, 4, 8]
SIGMAS = [3, 5, 10]


def main():
    df = load_dp_input()
    ref = build_reference(df)
    recs = list(dict.fromkeys(df["record_id"]))
    half_a, half_b = recs[0::2], recs[1::2]
    rows = []
    for sigma in SIGMAS:
        for lam in LAMBDAS:
            p = DPParams(switch_penalty=lam, sigma_bpm=sigma)
            ev = classify_all_records(df, p).merge(ref, on=["record_id", "window_index"])
            ev = ev[ev["ref_state_id"] >= 0]
            row = {"switch_penalty": lam, "sigma_bpm": sigma}
            for name, sub in (("all", ev),
                              ("half_A", ev[ev.record_id.isin(half_a)]),
                              ("half_B", ev[ev.record_id.isin(half_b)])):
                r = summarize(sub["ref_state_id"], sub["predicted_state_id"])
                key = "" if name == "all" else f"_{name}"
                row[f"accuracy{key}"] = r["accuracy"]
                row[f"macro_f1{key}"] = r["macro_f1"]
            row["state_changes"] = sum(count_state_changes(g.predicted_state_id)
                                       for _, g in ev.groupby("record_id"))
            rows.append(row)
    out = pd.DataFrame(rows)
    cfg.DP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.DP_OUTPUT_DIR / "dp_parameter_study.csv", index=False)
    viz.plot_parameter_study(out, cfg.DP_FIGURES_DIR / "parameter_study.png")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
