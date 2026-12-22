"""
main.py  (Member 4)  --  the final integrated application.

One command runs the WHOLE project on a record:

    ECG loading -> R-peak detection -> RR features -> Dynamic Programming
    -> rhythm episodes -> comparison with the MIT-BIH expert annotations

Usage (from the project root):

    python main/main.py                      # interactive: type a record number
    python main/main.py 100 208              # one or more records, no questions
    python main/main.py 208 --lam 2          # change the DP switch penalty
    python main/main.py 208 --no-save        # do not write CSV / figure
    python main/main.py --gui                # open the CardioInsight GUI (Member 3)

The GUI (gui/ folder, PySide6) is the visual front-end; this file is the single
entry point of the project.  Both use the same backend, so they give the same
DP states.  The command-line mode additionally compares with the expert annotations.

Outputs (unless --no-save):
    results/dp_output/analysis/record_<id>_states.csv   one row per window
    results/dp_output/analysis/record_<id>_states.png   heart rate + states

The three rhythm states are simplified EDUCATIONAL categories,
not clinical diagnoses.
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from main import config as cfg
from src.abnormality_scoring import DPParams, STATE_NAMES, NUM_STATES
from src.dp_algorithm import classify_all_records
from src.dp_evaluation import summarize
from src.dp_input import build_windows_for_record
from src.reference_labels import build_reference
from src import visualization as viz

ANALYSIS_DIR = cfg.DP_OUTPUT_DIR / "analysis"


# ------------------------------------------------------------ core logic ----
def state_episodes(pred):
    """
    Merge consecutive windows with the same predicted state into episodes.

    `pred` must be ONE record's DP output in chronological order.
    Returns a DataFrame: state_id, state, start_time_s, end_time_s,
    duration_s, n_windows.
    """
    ids = pred["predicted_state_id"].to_numpy()
    rows, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[start]:
            seg = pred.iloc[start:i]
            rows.append({
                "state_id": int(ids[start]),
                "state": STATE_NAMES[int(ids[start])],
                "start_time_s": float(seg["start_time_s"].iloc[0]),
                "end_time_s": float(seg["end_time_s"].iloc[-1]),
                "n_windows": i - start,
            })
            start = i
    episodes = pd.DataFrame(rows)
    episodes["duration_s"] = episodes["end_time_s"] - episodes["start_time_s"]
    return episodes


def analyze_record(record_id, params=None, compare_with_reference=True):
    """
    Run the complete chain on one MIT-BIH record and return a dictionary
    with everything the report / GUI needs.

    Raises FileNotFoundError if the record does not exist and ValueError if
    the record has too few heartbeats for even one feature window.
    """
    params = params or DPParams()
    params.validate()
    record_id = str(record_id).strip()

    # 1-3. load ECG -> detect R-peaks -> RR features (+ window times)
    windows = build_windows_for_record(record_id)
    if windows.empty:
        raise ValueError(
            f"Record {record_id}: too few heartbeats for one 10-beat window.")

    # 4. Dynamic Programming (never sees any expert label)
    pred = classify_all_records(windows, params, generate_plots=False)

    # 5. rhythm episodes
    episodes = state_episodes(pred)
    counts = (pred["predicted_state_id"].value_counts()
              .reindex(range(NUM_STATES), fill_value=0))

    result = {
        "record_id": record_id,
        "params": params,
        "n_windows": len(pred),
        "duration_s": float(pred["end_time_s"].iloc[-1]),
        "windows_per_state": {STATE_NAMES[s]: int(counts[s]) for s in range(NUM_STATES)},
        "episodes": episodes,
        "predictions": pred,
        "reference": None,
    }

    # 6. compare with the expert annotations (evaluation only)
    if compare_with_reference:
        try:
            ref = build_reference(windows)
        except FileNotFoundError:          # record without annotation file
            ref = None
        if ref is not None:
            ev = pred.merge(ref, on=["record_id", "window_index"], how="left")
            lab = ev[ev["ref_state_id"] >= 0]
            if len(lab):
                dp = summarize(lab["ref_state_id"], lab["predicted_state_id"])
                base = summarize(lab["ref_state_id"], lab["baseline_state_id"])
                result["reference"] = {
                    "n_windows": dp["n_windows"],
                    "dp_accuracy": dp["accuracy"],
                    "threshold_accuracy": base["accuracy"],
                    "confusion": dp["confusion"],
                }
            result["predictions"] = ev     # keeps ref_* columns for the plot
    return result


# ------------------------------------------------------------ presentation ---
def _mmss(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def print_report(result, max_episodes=25):
    """Human-readable summary of one analysis."""
    n = result["n_windows"]
    print("\n" + "=" * 62)
    print(f"  RECORD {result['record_id']}   "
          f"({result['duration_s'] / 60:.1f} min, {n} feature windows)")
    print("=" * 62)

    print("Time spent in each state (share of windows):")
    for state, count in result["windows_per_state"].items():
        print(f"  {state:<24} {count:5d}  ({100.0 * count / n:5.1f} %)")

    ep = result["episodes"]
    print(f"\nRhythm episodes found by the DP: {len(ep)}"
          f"  ({len(ep) - 1} state change{'s' if len(ep) != 2 else ''})")
    print(f"  {'#':>3}  {'start':>6} {'end':>6} {'dur(s)':>7}  state")
    for i, row in ep.head(max_episodes).iterrows():
        print(f"  {i + 1:>3}  {_mmss(row.start_time_s):>6} {_mmss(row.end_time_s):>6} "
              f"{row.duration_s:7.0f}  {row.state}")
    if len(ep) > max_episodes:
        print(f"  ... and {len(ep) - max_episodes} more (see the saved CSV)")

    ref = result["reference"]
    if ref:
        print(f"\nComparison with MIT-BIH expert beats ({ref['n_windows']} labelled windows):")
        print(f"  DP accuracy              : {100 * ref['dp_accuracy']:.1f} %")
        print(f"  threshold-only (no DP)   : {100 * ref['threshold_accuracy']:.1f} %")
        print("  (reference = heart-rate category of the true beats; see report)")
    else:
        print("\nNo expert annotation available for this record.")
    print("\nNote: states are simplified educational categories, not diagnoses.")


def save_outputs(result):
    """Write the per-window CSV and the states figure for this record."""
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    rid = result["record_id"]
    csv_path = ANALYSIS_DIR / f"record_{rid}_states.csv"
    png_path = ANALYSIS_DIR / f"record_{rid}_states.png"
    result["predictions"].to_csv(csv_path, index=False)
    viz.plot_record_states(result["predictions"], png_path, result["params"])
    print(f"Saved: {csv_path}\nSaved: {png_path}")
    return csv_path, png_path


def process_record(record_id, params, save=True, compare=True):
    """Analyse + print (+ save) one record. Returns True on success."""
    try:
        print(f"\nProcessing record {record_id} ...")
        result = analyze_record(record_id, params, compare)
        print_report(result)
        if save:
            save_outputs(result)
        return True
    except FileNotFoundError as error:
        print("\nError:", error)
    except ValueError as error:
        print("\nCannot analyse this record:", error)
    except Exception as error:                      # keep the program alive
        print("\nProcessing failed:", error)
    return False


# --------------------------------------------------------------------- GUI ---
def launch_gui():
    """
    Start the CardioInsight GUI (gui/ folder) in a separate Python process,
    so its Qt plotting backend cannot clash with the one used here.
    Returns the exit code of the GUI.
    """
    if importlib.util.find_spec("PySide6") is None:
        print("Cannot start the GUI: PySide6 is not installed.")
        print("Install it with:  pip install PySide6 matplotlib")
        return 3
    if not (PROJECT_DIR / "gui" / "main.py").is_file():
        print("Cannot start the GUI: the gui/ folder was not found.")
        return 3
    return subprocess.call([sys.executable, "-m", "gui.main"], cwd=str(PROJECT_DIR))


# --------------------------------------------------------------------- CLI ---
def build_parser():
    ap = argparse.ArgumentParser(
        description="ECG rhythm analysis with Dynamic Programming (MIT-BIH).")
    ap.add_argument("records", nargs="*", help="record numbers, e.g. 100 208")
    ap.add_argument("--gui", action="store_true",
                    help="open the CardioInsight graphical interface")
    ap.add_argument("--lam", type=float, help="DP switch penalty (default 1.0)")
    ap.add_argument("--sigma", type=float, help="DP sigma in bpm (default 5.0)")
    ap.add_argument("--hr-source", choices=["mean_rr", "mean_hr"])
    ap.add_argument("--no-save", action="store_true",
                    help="do not write the CSV and figure")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the comparison with expert annotations")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.gui:
        return launch_gui()

    params = DPParams()
    if args.lam is not None:
        params.switch_penalty = args.lam
    if args.sigma is not None:
        params.sigma_bpm = args.sigma
    if args.hr_source:
        params.hr_source = args.hr_source
    try:
        params.validate()
    except ValueError as error:
        print("Invalid parameter:", error)
        return 2

    save, compare = not args.no_save, not args.no_reference

    # non-interactive: records given on the command line
    if args.records:
        results = [process_record(r, params, save, compare) for r in args.records]
        return 0 if all(results) else 1

    # interactive menu
    print("\n======================================")
    print("   ECG RHYTHM ANALYSIS (Dynamic Programming)")
    print("======================================")
    print("\nMIT-BIH Arrhythmia Database")
    print("(use  python main/run_dp.py  to process all 48 records at once)")
    while True:
        try:
            record_id = input("\nEnter ECG record number (or 'exit' to quit): ").strip()
        except EOFError:
            break
        if record_id.lower() == "exit":
            print("\nExiting program. Goodbye!")
            break
        if not record_id.isdigit():
            print("Invalid input. Please enter a record number.")
            continue
        process_record(record_id, params, save, compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
