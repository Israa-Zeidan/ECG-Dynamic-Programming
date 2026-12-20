"""
config.py  (Member 2)  -- paths and default DP settings in one place.
Change numbers here (or pass a DPParams object) instead of editing the code.
"""
from pathlib import Path

from src.abnormality_scoring import DPParams

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
RESULTS_DIR = PROJECT_DIR / "results"

# DP input (built once by src/dp_input.py, read by the DP)
DP_INPUT_CSV = RESULTS_DIR / "dp_input" / "ecg_feature_windows.csv"

# DP outputs
DP_OUTPUT_DIR = RESULTS_DIR / "dp_output"
DP_PREDICTIONS_CSV = DP_OUTPUT_DIR / "dp_predictions.csv"
DP_EVAL_WINDOWS_CSV = DP_OUTPUT_DIR / "dp_evaluation_windows.csv"
DP_EVAL_SUMMARY_CSV = DP_OUTPUT_DIR / "dp_evaluation_summary.csv"
DP_EVAL_PER_CLASS_CSV = DP_OUTPUT_DIR / "dp_evaluation_per_class.csv"
DP_EVAL_PER_RECORD_CSV = DP_OUTPUT_DIR / "dp_evaluation_per_record.csv"
DP_CONFUSION_CSV = DP_OUTPUT_DIR / "dp_confusion_matrix.csv"
DP_FIGURES_DIR = DP_OUTPUT_DIR / "figures"

DEFAULT_PARAMS = DPParams()          # see src/abnormality_scoring.py
