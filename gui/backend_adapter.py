"""Backend integration boundary between the CardioInsight GUI and Members 1 & 2.

This is the ONLY file in ``gui/`` permitted to import or inspect modules inside
``src/``. All imports are guarded so the GUI runs standalone and displays honest
empty / "Backend Pending" states without fabricating any ECG signals, peaks, or
DP results. Compatible with Python 3.9.6+.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from datetime import datetime
import io
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project Directory Paths
# ---------------------------------------------------------------------------
PROJECT_DIR: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_DIR / "src"
DATASET_DIR: Path = PROJECT_DIR / "dataset"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

EXPECTED_BACKEND_MODULES: Tuple[str, ...] = (
    "ecg_loader.py",
    "peak_detection.py",
    "pipeline.py",
    "abnormality_scoring.py",
    "dp_algorithm.py",
    "dp_evaluation.py",
    "dp_input.py",
    "reference_labels.py",
    "visualization.py",
)

DEFAULT_STATE_NAMES: List[str] = ["State 0", "State 1", "State 2"]

DEFAULT_HR_SOURCES: Tuple[str, ...] = ("mean_rr", "mean_hr")
DEFAULT_DP_PARAMS: Dict[str, Any] = {
    "switch_penalty": 1.0,   # matches Member 2 DPParams default (lambda >= 0)
    "sigma_bpm": 5.0,        # sigma (positive float)
    "hr_source": "mean_rr",  # "mean_rr" or "mean_hr"
}

DP_TABLE_COLUMNS: Tuple[str, ...] = (
    "window_index",
    "score_0",
    "score_1",
    "score_2",
    "predecessor",
    "backpointer_0",
    "backpointer_1",
    "backpointer_2",
    "selected_state",
    "start_sample",
    "end_sample",
    "is_na",
)

# ---------------------------------------------------------------------------
# Guarded Optional Status Check (Members 1 & 2)
# ---------------------------------------------------------------------------
_BACKEND_IMPORT_ERROR: Optional[str] = None
try:
    if not SRC_DIR.is_dir():
        _BACKEND_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - defensive guard
    _BACKEND_IMPORT_ERROR = str(exc)


# ---------------------------------------------------------------------------
# Exceptions & Standardized Data Contracts
# ---------------------------------------------------------------------------
class BackendNotConnectedError(RuntimeError):
    """Raised when analysis is requested before Members 1 & 2 modules are wired."""

    def __init__(
        self,
        message: str,
        missing_modules: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.missing_modules: List[str] = list(missing_modules or [])


@dataclass
class AnalysisResult:
    """Standardized result payload consumed by all CardioInsight GUI pages."""

    record_id: Optional[str] = None
    source_file: Optional[str] = None
    sampling_rate: Optional[float] = None
    raw_signal: Optional[np.ndarray] = None
    filtered_signal: Optional[np.ndarray] = None
    r_peaks: Optional[np.ndarray] = None
    xqrs_peaks: Optional[np.ndarray] = None
    avg_hr_bpm: Optional[float] = None
    state_names: List[str] = field(default_factory=lambda: list(DEFAULT_STATE_NAMES))
    dp_table: Optional[pd.DataFrame] = None
    optimal_path: Optional[List[int]] = None
    predecessors: Optional[List[Optional[int]]] = None
    counts: Dict[str, int] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_DP_PARAMS))
    analysis_date: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    error: Optional[str] = None
    backend_connected: bool = False

    def __post_init__(self) -> None:
        if not self.state_names or len(self.state_names) != 3:
            normalized = list(self.state_names or [])
            while len(normalized) < 3:
                normalized.append(DEFAULT_STATE_NAMES[len(normalized)])
            self.state_names = normalized[:3]

        if self.optimal_path is not None and not self.counts:
            self.counts = compute_state_counts(self.optimal_path, self.state_names)

    @property
    def display_source(self) -> str:
        """Concise label describing the analyzed file or MIT-BIH record."""
        if self.record_id:
            return f"MIT-BIH {self.record_id}"
        if self.source_file:
            return Path(self.source_file).name
        return "Awaiting data"


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def compute_state_counts(
    optimal_path: Optional[Sequence[Optional[int]]],
    state_names: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Compute per-state window counts directly from an optimal DP path."""
    names = (
        list(state_names)
        if state_names and len(state_names) == 3
        else list(DEFAULT_STATE_NAMES)
    )
    counts: Dict[str, int] = {name: 0 for name in names}
    if optimal_path is None:
        return counts

    for state_val in optimal_path:
        if state_val is None:
            continue
        try:
            if isinstance(state_val, float) and math.isnan(state_val):
                continue
            idx = int(state_val)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(names):
            counts[names[idx]] += 1
    return counts


def _natural_record_sort_key(record_id: str) -> Tuple[int, Any]:
    match = re.fullmatch(r"\d+", record_id)
    if match:
        return (0, int(record_id))
    return (1, record_id.lower())


def _normalize_record_id(value: Any) -> Optional[str]:
    """Normalize MIT-BIH record IDs read from strings, ints, or float CSV cells."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d+\.0+", text):
        return text.split(".", 1)[0]
    return text


def _to_1d_channel(signal: np.ndarray, channel_index: int = 0) -> np.ndarray:
    """Extract a single 1D float64 ECG lead from a 1D or (samples, channels) array."""
    arr = np.asarray(signal, dtype=float)
    if arr.ndim == 2:
        col = min(max(0, channel_index), arr.shape[1] - 1)
        return np.ascontiguousarray(arr[:, col], dtype=float)
    return np.ascontiguousarray(arr.ravel(), dtype=float)


def _optional_int_list(series: Sequence[Any]) -> List[Optional[int]]:
    """Convert a sequence of numeric/nullable sample values into Optional[int]."""
    out: List[Optional[int]] = []
    for val in series:
        if val is None:
            out.append(None)
            continue
        try:
            if pd.isna(val):
                out.append(None)
                continue
            fval = float(val)
            if not math.isfinite(fval):
                out.append(None)
                continue
            out.append(int(round(fval)))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _build_dp_dataframe(
    dp_scores: np.ndarray,
    back_ptrs: np.ndarray,
    optimal_path: Sequence[int],
    hr_bpm: np.ndarray,
    start_samples: Sequence[Optional[int]],
    end_samples: Sequence[Optional[int]],
) -> pd.DataFrame:
    """Build the standardized DP table preserving Python int/None dtypes."""
    num_windows = len(optimal_path)
    window_indices = [int(t) for t in range(num_windows)]
    score_0 = [float(dp_scores[t, 0]) for t in range(num_windows)]
    score_1 = [float(dp_scores[t, 1]) for t in range(num_windows)]
    score_2 = [float(dp_scores[t, 2]) for t in range(num_windows)]

    # Predecessor of the selected optimal state (used by Backtracking page)
    pred_col: List[Optional[int]] = []

    # Complete B matrix: predecessor for each of the 3 states at each window
    backpointer_0: List[Optional[int]] = []
    backpointer_1: List[Optional[int]] = []
    backpointer_2: List[Optional[int]] = []

    for t in range(num_windows):
        if t == 0:
            pred_col.append(None)

            backpointer_0.append(None)
            backpointer_1.append(None)
            backpointer_2.append(None)
        else:
            raw_pred = int(back_ptrs[t, int(optimal_path[t])])
            pred_col.append(None if raw_pred < 0 else raw_pred)

            backpointer_0.append(
                None if int(back_ptrs[t, 0]) < 0 else int(back_ptrs[t, 0])
            )
            backpointer_1.append(
                None if int(back_ptrs[t, 1]) < 0 else int(back_ptrs[t, 1])
            )
            backpointer_2.append(
                None if int(back_ptrs[t, 2]) < 0 else int(back_ptrs[t, 2])
            )

    selected_states = [int(s) for s in optimal_path]
    starts = [
        start_samples[t] if t < len(start_samples) else None
        for t in range(num_windows)
    ]
    ends = [
        end_samples[t] if t < len(end_samples) else None
        for t in range(num_windows)
    ]
    is_na_flags = [bool(not np.isfinite(hr_bpm[t])) for t in range(num_windows)]

    return pd.DataFrame(
        {
            "window_index": pd.Series(window_indices, dtype="int64"),
            "score_0": pd.Series(score_0, dtype="float64"),
            "score_1": pd.Series(score_1, dtype="float64"),
            "score_2": pd.Series(score_2, dtype="float64"),
            "predecessor": pd.Series(pred_col, dtype=object),

            "backpointer_0": pd.Series(backpointer_0, dtype=object),
            "backpointer_1": pd.Series(backpointer_1, dtype=object),
            "backpointer_2": pd.Series(backpointer_2, dtype=object),

            "selected_state": pd.Series(selected_states, dtype="int64"),
            "start_sample": pd.Series(starts, dtype=object),
            "end_sample": pd.Series(ends, dtype=object),
            "is_na": pd.Series(is_na_flags, dtype=bool),
        },
        columns=list(DP_TABLE_COLUMNS),
    )


def _compute_avg_hr(hr_bpm: np.ndarray) -> Optional[float]:
    finite_hr = hr_bpm[np.isfinite(hr_bpm)]
    if finite_hr.size == 0:
        return None
    return float(np.mean(finite_hr))


def _load_member1_waveform(
    record_id: str,
    channel_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, Optional[np.ndarray]]:
    """Load, filter, and detect R-peaks (adaptive + optional XQRS) for a MIT-BIH record."""
    try:
        from src.ecg_loader import load_ecg_record
        from src.peak_detection import detect_r_peaks_adaptive, detect_r_peaks_xqrs
        from src.preprocessing import preprocess_ecg
    except ImportError as exc:
        raise BackendNotConnectedError(
            "Unable to import Member 1 waveform modules (check wfdb/scipy and src/): "
            f"{exc}",
            missing_modules=[],
        ) from exc

    with contextlib.redirect_stdout(io.StringIO()):
        ecg_signal, fs, _ = load_ecg_record(record_id)
        filtered_signal = preprocess_ecg(ecg_signal, fs)
        r_peaks = np.asarray(
            detect_r_peaks_adaptive(ecg_signal, fs, channel_index=channel_index),
            dtype=int,
        )
        xqrs_peaks: Optional[np.ndarray] = None
        try:
            xqrs_raw = detect_r_peaks_xqrs(ecg_signal, fs, channel_index=channel_index)
            if xqrs_raw is not None:
                xqrs_peaks = np.asarray(xqrs_raw, dtype=int).ravel()
        except Exception:
            xqrs_peaks = None

    raw_1d = _to_1d_channel(ecg_signal, channel_index)
    filt_1d = _to_1d_channel(filtered_signal, channel_index)
    return raw_1d, filt_1d, float(fs), r_peaks.ravel(), xqrs_peaks


def _read_csv_dataframe(path: Path) -> pd.DataFrame:
    """Read a validated CSV file using the same encodings as preview."""
    last_exc: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                on_bad_lines="error",
                low_memory=False,
            )
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise ValueError(f"Unable to decode CSV file '{path.name}': {last_exc}")


def discover_mitbih_records(dataset_dir: Optional[Union[Path, str]] = None) -> List[str]:
    """Scan ``dataset/`` for MIT-BIH header files (``*.hea``) and return record IDs."""
    target_dir = Path(dataset_dir) if dataset_dir is not None else DATASET_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return []
    try:
        stems = {
            path.stem.strip()
            for path in target_dir.glob("*.hea")
            if path.is_file() and path.stem.strip()
        }
    except OSError:
        return []
    return sorted(stems, key=_natural_record_sort_key)


def get_missing_backend_modules(src_dir: Optional[Path] = None) -> List[str]:
    """Return expected Member 1 & 2 module filenames missing from ``src/``."""
    target_dir = src_dir if src_dir is not None else SRC_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return list(EXPECTED_BACKEND_MODULES)
    return [
        filename
        for filename in EXPECTED_BACKEND_MODULES
        if not (target_dir / filename).is_file()
    ]


def is_backend_available(src_dir: Optional[Path] = None) -> bool:
    """Return True only when all expected Member 1 & 2 modules exist in ``src/``."""
    if _BACKEND_IMPORT_ERROR is not None:
        return False
    return len(get_missing_backend_modules(src_dir)) == 0


def get_backend_status_message(src_dir: Optional[Path] = None) -> str:
    """Return a clear, user-facing description of backend module availability."""
    if _BACKEND_IMPORT_ERROR is not None:
        return f"Backend import error: {_BACKEND_IMPORT_ERROR}"
    missing = get_missing_backend_modules(src_dir)
    if not missing:
        return (
            "All 9 Member 1 & 2 modules found in src/ and connected. "
            "Ready for live ECG signal plotting and 3-state Viterbi DP analysis."
        )
    target_dir = src_dir if src_dir is not None else SRC_DIR
    if not target_dir.exists():
        return (
            f"Backend directory not found ({target_dir}). "
            f"Missing {len(missing)} of {len(EXPECTED_BACKEND_MODULES)} M1/M2 modules: "
            + ", ".join(missing)
        )
    return (
        f"Backend Pending: {len(missing)} of {len(EXPECTED_BACKEND_MODULES)} M1/M2 modules "
        f"missing from src/: " + ", ".join(missing)
    )


def validate_dp_params(params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate and normalize Member 2 DP parameters."""
    raw = dict(DEFAULT_DP_PARAMS)
    if params is not None:
        raw.update(params)

    try:
        switch_penalty = float(raw["switch_penalty"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Switch penalty (λ) must be a valid number.") from exc
    if not math.isfinite(switch_penalty) or switch_penalty < 0.0:
        raise ValueError("Switch penalty (λ) must be a non-negative finite number.")

    try:
        sigma_bpm = float(raw["sigma_bpm"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Sigma BPM (σ) must be a valid number.") from exc
    if not math.isfinite(sigma_bpm) or sigma_bpm <= 0.0:
        raise ValueError("Sigma BPM (σ) must be a positive finite number.")

    hr_source = str(raw["hr_source"]).strip()
    if hr_source not in DEFAULT_HR_SOURCES:
        raise ValueError(
            f"Invalid hr_source '{hr_source}'. Expected one of: {', '.join(DEFAULT_HR_SOURCES)}."
        )

    return {
        "switch_penalty": switch_penalty,
        "sigma_bpm": sigma_bpm,
        "hr_source": hr_source,
    }


def validate_and_preview_csv(
    file_path: Union[str, Path],
    preview_rows: int = 8,
) -> Dict[str, Any]:
    """Validate a user-selected CSV file and return metadata plus a safe preview."""
    path = Path(file_path)
    base_result: Dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "size_kb": 0.0,
        "row_count": 0,
        "col_count": 0,
        "columns": [],
        "preview_df": None,
        "encoding": None,
        "is_valid": False,
        "error": None,
    }

    if not str(file_path).strip():
        base_result["error"] = "No file path was provided."
        return base_result

    if not path.exists() or not path.is_file():
        base_result["error"] = f"File not found: {path.name}"
        return base_result

    if path.suffix.lower() != ".csv":
        base_result["error"] = (
            f"Unsupported file type '{path.suffix or '(none)'}'. "
            "Please select a .csv file."
        )
        return base_result

    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        base_result["error"] = f"Could not inspect file metadata: {exc}"
        return base_result

    base_result["size_kb"] = round(size_bytes / 1024.0, 2)
    if size_bytes == 0:
        base_result["error"] = "The selected CSV file is empty (0 bytes)."
        return base_result

    parsed_df: Optional[pd.DataFrame] = None
    used_encoding: Optional[str] = None
    last_decode_error: Optional[Exception] = None

    for encoding in ("utf-8-sig", "latin-1"):
        try:
            parsed_df = pd.read_csv(
                path,
                encoding=encoding,
                on_bad_lines="error",
                low_memory=False,
            )
            used_encoding = encoding
            break
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            continue
        except pd.errors.EmptyDataError:
            base_result["error"] = "The CSV file contains no readable header or rows."
            return base_result
        except pd.errors.ParserError as exc:
            base_result["error"] = (
                f"Malformed or ragged CSV structure detected. Parser detail: {exc}"
            )
            return base_result
        except Exception as exc:
            base_result["error"] = f"Failed to parse CSV file: {exc}"
            return base_result

    if parsed_df is None:
        base_result["error"] = (
            f"Unable to decode CSV using UTF-8 or Latin-1 encoding: {last_decode_error}"
        )
        return base_result

    if len(parsed_df.columns) == 0:
        base_result["error"] = "The CSV file has no columns."
        return base_result

    if len(parsed_df) == 0:
        base_result["error"] = "The CSV file has headers but contains 0 data rows."
        return base_result

    if used_encoding == "latin-1":
        try:
            with path.open("rb") as handle:
                sample = handle.read(2048)
            if b"\x00" in sample:
                base_result["error"] = (
                    "The selected file appears to contain binary data rather than plain CSV text."
                )
                return base_result
        except OSError:
            pass

    columns = [str(col) for col in parsed_df.columns]
    row_limit = max(1, int(preview_rows))
    preview_df = parsed_df.head(row_limit).copy()

    base_result.update(
        {
            "row_count": int(len(parsed_df)),
            "col_count": int(len(columns)),
            "columns": columns,
            "preview_df": preview_df,
            "encoding": used_encoding,
            "is_valid": True,
            "error": None,
        }
    )
    return base_result


def run_analysis(
    source_type: str,
    source_value: Union[str, Path],
    params: Optional[Dict[str, Any]] = None,
) -> AnalysisResult:
    """Execute the full M1 -> M2 analysis pipeline and return an :class:`AnalysisResult`."""
    validated_params = validate_dp_params(params)

    normalized_source = str(source_type).strip().lower()
    if normalized_source not in ("csv", "mitbih"):
        raise ValueError("source_type must be either 'csv' or 'mitbih'.")

    source_str = str(source_value).strip() if source_value is not None else ""
    if not source_str:
        raise ValueError("Please select a CSV file or MIT-BIH record before running analysis.")

    missing = get_missing_backend_modules()
    if missing:
        raise BackendNotConnectedError(
            "Backend Pending — Member 1 & Member 2 analysis modules are not connected yet. "
            f"Missing {len(missing)} file(s) in proj2/src/: {', '.join(missing)}. "
            "No synthetic or fabricated results were generated.",
            missing_modules=missing,
        )

    try:
        from src.abnormality_scoring import DPParams, STATE_NAMES
        from src.dp_algorithm import classify_record
    except ImportError as exc:
        raise BackendNotConnectedError(
            f"Unable to import Member 2 DP modules from proj2/src/: {exc}",
            missing_modules=[],
        ) from exc

    dp_params = DPParams(
        sigma_bpm=validated_params["sigma_bpm"],
        switch_penalty=validated_params["switch_penalty"],
        hr_source=validated_params["hr_source"],
    )
    state_names: List[str] = [STATE_NAMES[0], STATE_NAMES[1], STATE_NAMES[2]]

    if normalized_source == "mitbih":
        record_id = source_str
        if record_id.lower().endswith((".hea", ".dat", ".atr")):
            record_id = Path(record_id).stem.strip()
        if not (DATASET_DIR / f"{record_id}.hea").is_file():
            raise ValueError(
                f"MIT-BIH record '{record_id}' was not found in {DATASET_DIR}."
            )

        try:
            from src.dp_input import WINDOW_SIZE
            from src.feature_extraction import extract_features
        except ImportError as exc:
            raise BackendNotConnectedError(
                f"Unable to import Member 1/2 window extraction modules: {exc}",
                missing_modules=[],
            ) from exc

        raw_1d, filt_1d, fs, r_peaks, xqrs_peaks = _load_member1_waveform(record_id)
        with contextlib.redirect_stdout(io.StringIO()):
            features_list = extract_features(r_peaks, fs, window_size=WINDOW_SIZE)

        if not features_list:
            raise ValueError(
                f"Record {record_id} produced 0 feature windows "
                f"(detected {len(r_peaks)} R-peaks; need at least {WINDOW_SIZE + 1})."
            )

        rows: List[Dict[str, Any]] = []
        start_samples: List[Optional[int]] = []
        end_samples: List[Optional[int]] = []
        for k, feat in enumerate(features_list):
            s_idx = int(r_peaks[k * WINDOW_SIZE])
            e_idx = int(r_peaks[k * WINDOW_SIZE + WINDOW_SIZE])
            start_samples.append(s_idx)
            end_samples.append(e_idx)
            rows.append(
                {
                    "record_id": record_id,
                    "window_index": k,
                    "start_sample": s_idx,
                    "end_sample": e_idx,
                    "sampling_rate": fs,
                    **feat,
                }
            )
        features_df = pd.DataFrame(rows)
        path, _, hr_bpm, dp_scores, back_ptrs = classify_record(features_df, dp_params)
        optimal_path = [int(s) for s in path]
        dp_table = _build_dp_dataframe(
            dp_scores, back_ptrs, optimal_path, hr_bpm, start_samples, end_samples
        )
        predecessors: List[Optional[int]] = list(dp_table["predecessor"].tolist())

        return AnalysisResult(
            record_id=record_id,
            source_file=None,
            sampling_rate=fs,
            raw_signal=raw_1d,
            filtered_signal=filt_1d,
            r_peaks=r_peaks,
            xqrs_peaks=xqrs_peaks,
            avg_hr_bpm=_compute_avg_hr(hr_bpm),
            state_names=state_names,
            dp_table=dp_table,
            optimal_path=optimal_path,
            predecessors=predecessors,
            counts=compute_state_counts(optimal_path, state_names),
            params=validated_params,
            backend_connected=True,
        )

    # -----------------------------------------------------------------------
    # CSV Analysis Mode (Member 1/2 feature CSVs, e.g. adaptive_features_100.csv)
    # -----------------------------------------------------------------------
    csv_path = Path(source_str)
    if not csv_path.is_file():
        raise ValueError(f"Selected CSV file no longer exists: {csv_path.name}")

    df = _read_csv_dataframe(csv_path)
    if len(df) == 0:
        raise ValueError(f"CSV file '{csv_path.name}' contains 0 data rows.")

    hr_col = validated_params["hr_source"]
    if hr_col not in df.columns:
        available_hr = [c for c in DEFAULT_HR_SOURCES if c in df.columns]
        hint = (
            f" Try setting Heart Rate Source to '{available_hr[0]}'."
            if available_hr
            else " Please upload a feature-window CSV containing 'mean_rr' or 'mean_hr', "
                 "or use 'Select MIT-BIH Record' to analyze a waveform from dataset/."
        )
        raise ValueError(
            f"CSV '{csv_path.name}' is missing required column '{hr_col}'.{hint}"
        )

    matched_record_id: Optional[str] = None
    if "record_id" in df.columns:
        unique_ids = sorted(
            {
                rid
                for rid in (_normalize_record_id(v) for v in df["record_id"].tolist())
                if rid is not None
            },
            key=_natural_record_sort_key,
        )
        if len(unique_ids) > 1:
            preview = ", ".join(unique_ids[:5])
            raise ValueError(
                f"CSV '{csv_path.name}' contains {len(unique_ids)} records "
                f"({preview}{'...' if len(unique_ids) > 5 else ''}). "
                "Please select a single-record CSV (e.g., adaptive_features_100.csv) "
                "or choose a MIT-BIH record directly so states do not mix across patients."
            )
        if len(unique_ids) == 1:
            matched_record_id = unique_ids[0]

    # Sort windows chronologically before Viterbi DP.
    if "window_index" in df.columns:
        df = df.sort_values("window_index", kind="mergesort").reset_index(drop=True)
    elif "window_number" in df.columns:
        df = df.sort_values("window_number", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    dp_input_df = df.copy()
    dp_input_df[hr_col] = pd.to_numeric(dp_input_df[hr_col], errors="coerce")

    path, _, hr_bpm, dp_scores, back_ptrs = classify_record(dp_input_df, dp_params)
    optimal_path = [int(s) for s in path]

    fs_val: Optional[float] = None
    if "sampling_rate" in df.columns:
        sr_series = pd.to_numeric(df["sampling_rate"], errors="coerce").dropna()
        if not sr_series.empty:
            fs_val = float(sr_series.iloc[0])

    # Load matching raw waveform from dataset/ if this CSV maps to a local MIT-BIH record.
    raw_1d: Optional[np.ndarray] = None
    filt_1d: Optional[np.ndarray] = None
    r_peaks: Optional[np.ndarray] = None
    xqrs_peaks: Optional[np.ndarray] = None

    if matched_record_id and (DATASET_DIR / f"{matched_record_id}.hea").is_file():
        raw_1d, filt_1d, loaded_fs, r_peaks, xqrs_peaks = _load_member1_waveform(
            matched_record_id
        )
        fs_val = loaded_fs

    num_windows = len(optimal_path)
    if "start_sample" in df.columns and "end_sample" in df.columns:
        start_samples = _optional_int_list(df["start_sample"].tolist())
        end_samples = _optional_int_list(df["end_sample"].tolist())
    elif r_peaks is not None:
        window_size = 10
        try:
            from src.dp_input import WINDOW_SIZE as M2_WINDOW_SIZE
            window_size = int(M2_WINDOW_SIZE)
        except Exception:
            pass
        start_samples = []
        end_samples = []
        for k in range(num_windows):
            end_pos = k * window_size + window_size
            if end_pos < len(r_peaks):
                start_samples.append(int(r_peaks[k * window_size]))
                end_samples.append(int(r_peaks[end_pos]))
            else:
                start_samples.append(None)
                end_samples.append(None)
    else:
        start_samples = [None] * num_windows
        end_samples = [None] * num_windows

    dp_table = _build_dp_dataframe(
        dp_scores, back_ptrs, optimal_path, hr_bpm, start_samples, end_samples
    )
    predecessors = list(dp_table["predecessor"].tolist())

    return AnalysisResult(
        record_id=matched_record_id,
        source_file=str(csv_path),
        sampling_rate=fs_val,
        raw_signal=raw_1d,
        filtered_signal=filt_1d,
        r_peaks=r_peaks,
        xqrs_peaks=xqrs_peaks,
        avg_hr_bpm=_compute_avg_hr(hr_bpm),
        state_names=state_names,
        dp_table=dp_table,
        optimal_path=optimal_path,
        predecessors=predecessors,
        counts=compute_state_counts(optimal_path, state_names),
        params=validated_params,
        backend_connected=True,
    )