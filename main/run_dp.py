"""
run_dp.py  (Member 2)  -- main entry point for the DP part.

    python main/run_dp.py                 # all records, default parameters
    python main/run_dp.py --records 100 208 --lam 2 --sigma 5
    python main/run_dp.py --rebuild-input # regenerate the DP input CSV first

Steps
  1. read results/dp_input/ecg_feature_windows.csv (build it if missing)
  2. run the Viterbi DP per record            -> dp_predictions.csv
  3. build reference labels from expert beats -> EVALUATION ONLY
  4. metrics, confusion matrix, figures
"""
import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from main import config as cfg
from src.abnormality_scoring import DPParams, STATE_NAMES
from src.dp_algorithm import classify_all_records
from src.dp_evaluation import summarize, count_state_changes
from src.dp_input import build_dp_input
from src.reference_labels import build_reference
from src import visualization as viz


def load_dp_input(record_ids=None, rebuild=False):
    if rebuild or not cfg.DP_INPUT_CSV.exists():
        ids = [l.strip() for l in open(cfg.DATASET_DIR / "RECORDS") if l.strip()]
        print("Building DP input CSV ...")
        build_dp_input(ids, cfg.DP_INPUT_CSV)
    df = pd.read_csv(cfg.DP_INPUT_CSV, dtype={"record_id": str})
    if record_ids:
        wanted = [str(r) for r in record_ids]
        unknown = sorted(set(wanted) - set(df["record_id"]))
        if unknown:
            raise ValueError(f"Records not in DP input: {unknown}")
        df = df[df["record_id"].isin(wanted)]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", help="record ids (default: all)")
    ap.add_argument("--lam", type=float, help="switch_penalty")
    ap.add_argument("--sigma", type=float, help="sigma_bpm")
    ap.add_argument("--hr-source", choices=["mean_rr", "mean_hr"])
    ap.add_argument("--rebuild-input", action="store_true")
    ap.add_argument("--plots", nargs="*", default=["100", "101", "208", "207"],
                    help="records to plot")
    a = ap.parse_args()

    params = DPParams()
    if a.lam is not None: params.switch_penalty = a.lam
    if a.sigma is not None: params.sigma_bpm = a.sigma
    if a.hr_source: params.hr_source = a.hr_source
    params.validate()
    print("Parameters:", params)

    df = load_dp_input(a.records, a.rebuild_input)
    print(f"DP input: {len(df)} windows, {df['record_id'].nunique()} records")

    # ---- DP (no access to expert labels) ----
    pred = classify_all_records(df, params, generate_plots=True)
    cfg.DP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(cfg.DP_PREDICTIONS_CSV, index=False)
    print("Saved", cfg.DP_PREDICTIONS_CSV)

    # ---- evaluation (reference used only from here on) ----
    ref = build_reference(df)
    ev = pred.merge(ref, on=["record_id", "window_index"], how="left")
    ev.to_csv(cfg.DP_EVAL_WINDOWS_CSV, index=False)
    lab = ev[ev["ref_state_id"] >= 0]
    clear = lab[(~lab["ref_mixed"]) & (~lab["ref_borderline"])]

    rows, per_class_all = [], []
    for subset_name, sub in (("all labelled windows", lab),
                             ("clear-cut windows only", clear)):
        for method, col in (("DP", "predicted_state_id"),
                            ("threshold (no DP)", "baseline_state_id")):
            r = summarize(sub["ref_state_id"], sub[col])
            changes = sum(count_state_changes(g[col])
                          for _, g in sub.groupby("record_id"))
            rows.append({"subset": subset_name, "method": method,
                         "n_windows": r["n_windows"], "accuracy": r["accuracy"],
                         "macro_f1": r["macro_f1"], "state_changes": changes})
            pc = r["per_class"].copy(); pc.insert(0, "method", method)
            pc.insert(0, "subset", subset_name); per_class_all.append(pc)
            if subset_name.startswith("all") and method == "DP":
                cm = r["confusion"]
    pd.DataFrame(rows).to_csv(cfg.DP_EVAL_SUMMARY_CSV, index=False)
    pd.concat(per_class_all).to_csv(cfg.DP_EVAL_PER_CLASS_CSV, index=False)
    pd.DataFrame(cm, index=[f"ref_{STATE_NAMES[i]}" for i in range(3)],
                 columns=[f"pred_{STATE_NAMES[i]}" for i in range(3)]
                 ).to_csv(cfg.DP_CONFUSION_CSV)

    per_rec = []
    for rid, g in lab.groupby("record_id", sort=False):
        per_rec.append({
            "record_id": rid, "n_windows": len(g),
            "acc_dp": (g.predicted_state_id == g.ref_state_id).mean(),
            "acc_threshold": (g.baseline_state_id == g.ref_state_id).mean(),
            "changes_ref": count_state_changes(g.ref_state_id),
            "changes_dp": count_state_changes(g.predicted_state_id),
            "changes_threshold": count_state_changes(g.baseline_state_id)})
    pd.DataFrame(per_rec).to_csv(cfg.DP_EVAL_PER_RECORD_CSV, index=False)

    print("\n", pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nConfusion matrix, DP, all labelled windows (rows=reference):\n", cm)

    # ---- figures ----
    cfg.DP_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    viz.plot_confusion_matrix(cm, cfg.DP_FIGURES_DIR / "confusion_matrix_dp.png",
                              "DP vs window reference (all labelled windows)")
    for rid in a.plots:
        g = ev[ev["record_id"] == rid]
        if len(g):
            viz.plot_record_states(g, cfg.DP_FIGURES_DIR / f"states_record_{rid}.png", params)
    print("Figures in", cfg.DP_FIGURES_DIR)


if __name__ == "__main__":
    main()
