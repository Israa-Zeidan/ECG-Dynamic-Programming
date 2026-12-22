# ECG Abnormality Detection with Dynamic Programming

An educational ECG analysis project that detects R-peaks, summarizes heart-rate behavior in consecutive windows, and uses a Viterbi-style dynamic programming (DP) algorithm to classify each window as normal, suspected tachycardia, or suspected bradycardia. A PySide6 desktop application provides an interactive interface for analysis and visualization.

> **Medical disclaimer:** This project is for education and algorithm demonstration only. Its simplified heart-rate categories are not clinical diagnoses and must not be used for medical decision-making.

## Quick start

```bash
python -m pip install -r requirements.txt     # see Installation for a virtual environment
# put the MIT-BIH records in dataset/           (see Dataset)

python main/main.py --gui                     # graphical interface (CardioInsight)
python main/main.py 208                       # command-line analysis of one record
python main/run_dp.py                         # all 48 records + evaluation + figures
python -m unittest discover -s tests          # automated tests (107 tests, about 15 s)
```

## Team and workflow

The project was built in stages, each owned by one member.

| Stage | Member | Work | Main files |
|---|---|---|---|
| 1 | Member 1 - `Ashraqat Ahmed` | Dataset selection, ECG loading, preprocessing, R-peak detection (initial adaptive detector), RR/feature extraction, detector evaluation | `src/ecg_loader.py`, `src/preprocessing.py`, `src/peak_detection.py`, `src/feature_extraction.py`, `src/pipeline.py`, `main/*detector*.py` |
| 2 | Member 2 - `Israa Mohamed` | Dynamic programming: states, costs, Viterbi, backtracking, reference labels, DP evaluation | `src/abnormality_scoring.py`, `src/dp_algorithm.py`, `src/backtracking.py`, `src/dp_input.py`, `src/reference_labels.py`, `src/dp_evaluation.py`, `src/visualization.py`, `main/run_dp.py`, `main/dp_parameter_study.py` |
| 3 | Member 3 - `Manal Hady` | Desktop GUI | `gui/` |
| 4 | Member 4 - `Malak Mohamed` | Testing of all stages, threshold-factor adjustment, command-line program | `tests/`, `main/main.py` |

`main/main.py` and the GUI each connect to the processing and DP code, but the repository still contains separate scripts, demos, and studies from the individual stages.

## Detector threshold tuning

Testing showed a problem with the adaptive detector on records 104, 114, and 228, which led to changes to its threshold factor in `src/peak_detection.py`:

| Threshold factor | Outcome |
|---:|---|
| 0.25 | Initial value. Testing showed problems on records 104, 114, and 228. |
| 0.10 | Too sensitive: T-waves were detected as extra beats (double detections) in many cases. |
| 0.12 | Current value. Results are close to what we expected, except for record 114. |

We accepted 0.12, with record 114 as a known remaining limitation.

## Problem and objectives

Heart-rate estimates from individual ECG windows can fluctuate because of noise, missed beats, or borderline rates. Classifying each window independently can therefore produce an implausibly jumpy sequence. This project explores whether a temporal model can make the sequence more consistent.

The project aims to:

- Load ECG records and detect R-peaks.
- Derive RR-interval and heart-rate features from successive beats.
- Apply dynamic programming to find a low-cost sequence of rhythm states, penalizing unnecessary state changes.
- Compare detector output with expert beat annotations and evaluate DP output against a simplified, expert-beat-derived heart-rate reference.
- Make the processing and DP decisions inspectable through plots and the desktop GUI.

## Dataset

The project is designed for the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). The dataset is not included in this repository. Obtain it from PhysioNet and place the extracted record files in `dataset/` at the project root. The DP batch workflow also expects the database's `RECORDS` index file there.

The loader uses WFDB record files (for example, a record's `.hea` and signal data files); evaluation additionally reads expert `.atr` annotations. The `dataset/` directory is excluded from Git, so obtain the data separately before running dataset-backed commands or tests.

## Processing workflow

1. **Load ECG:** `src/ecg_loader.py` reads a MIT-BIH record with WFDB and selects a signal channel.
2. **Preprocess for detection:** The adaptive detector applies its own 5–18 Hz QRS-focused band-pass filter, followed by differentiation, squaring, moving-window integration, adaptive thresholding, and R-peak localization. `src/preprocessing.py` also provides a standalone 0.5–40 Hz Butterworth filter; the current `src/pipeline.py` does not call that helper because the adaptive detector filters internally.
3. **Detect R-peaks:** The primary feature pipeline uses the adaptive detector. WFDB XQRS is also available for comparison and evaluation.
4. **Calculate RR intervals:** Consecutive detected R-peak sample positions are converted to seconds using the record's sampling rate. Instantaneous heart rate is calculated as `60 / RR`.
5. **Extract features:** Ten consecutive RR intervals form each non-overlapping window by default. The project records mean and standard deviation of RR, mean and standard deviation of instantaneous heart rate, and mean absolute successive-RR difference.
6. **Classify windows with DP:** By default, the classifier estimates a window's heart rate as `60 / mean_rr`. It computes observation costs for each state and transition costs between adjacent windows, then applies Viterbi dynamic programming and backtracking to select the minimum-cost state sequence.
7. **Evaluate separately:** Expert beat annotations are used only to construct evaluation references and compare R-peak detectors. The DP classifier itself does not read expert annotations. The three-state reference is derived from expert-beat RR intervals using the same 60/100 bpm thresholds; it is not an expert rhythm-episode label.

`main/main.py` is the command-line program. For one record it runs the whole chain above (load, detect, features, DP), merges consecutive windows into rhythm episodes, compares the result with the expert-beat reference, and saves a CSV and a figure; with `--gui` it opens the desktop GUI. `main/run_dp.py` does the same DP and evaluation for all records at once. The command line and the GUI use the same backend and produce identical state sequences.

## Rhythm states

The default adult heart-rate boundaries are defined in `src/abnormality_scoring.py`:

| State | Window heart rate | Interpretation in this project |
|---|---:|---|
| **Normal** | 60–100 bpm, inclusive | Within the project's normal-rate range |
| **Suspected tachycardia** | Above 100 bpm | Rate is above the normal range |
| **Suspected bradycardia** | Below 60 bpm | Rate is below the normal range |

These are simplified rate categories, not diagnoses of arrhythmias. The DP uses distance-based observation costs and a state-switch penalty, so a borderline window can be resolved in the context of neighboring windows instead of forcing a hard change at every threshold crossing.

## Installation

Use Python 3.9.6 or newer. From the project root, create and activate a virtual environment, then install the GUI requirements and the additional signal-processing/backend dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, the equivalent environment commands are:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependencies used by the project are:

- **NumPy** and **SciPy** for signal and numerical processing.
- **WFDB** for MIT-BIH records and annotations.
- **pandas** for feature windows, evaluation tables, and CSV input/output.
- **Matplotlib** for figures and embedded GUI plots.
- **PySide6** for the desktop GUI.
- **ReportLab** for GUI PDF report export.

`requirements.txt` includes `requirements_gui.txt` (NumPy, pandas, Matplotlib, PySide6, and ReportLab) and adds `wfdb` and `scipy`, which are imported by the ECG backend.

## Running the project

Run commands from the `proj2/` project root.

### Command-line analysis of one or more records

```powershell
python main/main.py                 # interactive: enter a record number, or exit
python main/main.py 100 208         # one or more records, no prompts
python main/main.py 208 --lam 2     # change the DP switch penalty (also: --sigma, --hr-source)
python main/main.py 208 --no-save   # do not write files
python main/main.py --gui           # open the desktop GUI
```

For each record the program prints the time spent in each state, the rhythm episodes found by the DP (start, end, duration), and the agreement with the expert-beat reference for both the DP and a simple per-window threshold. It saves `results/dp_output/analysis/record_<id>_states.csv` (one row per window) and a matching `.png`. `--no-reference` skips the comparison with the annotations. An unknown record or an invalid parameter prints a clear message and returns a non-zero exit code instead of crashing.

### Dynamic programming classification and evaluation

```powershell
python main/run_dp.py
```

This processes all IDs in `dataset/RECORDS`. If the DP input CSV does not exist, it builds the input from the dataset first. To process selected records and set parameters:

```powershell
python main/run_dp.py --records 100 208 --lam 2 --sigma 5
```

The CLI also supports `--hr-source mean_rr` or `--hr-source mean_hr`, `--rebuild-input`, and `--plots 100 208`.

### Desktop GUI

```powershell
python gui/main.py
```

Alternatively:

```powershell
python -m gui.main
python main/main.py --gui
```

The GUI can use a local MIT-BIH record or a supported CSV input, configure DP parameters, inspect visualizations and results, and export CSV or PDF reports. MIT-BIH analysis requires the dataset in `dataset/`.

### Optional batch and study scripts

```powershell
python export_all_adaptive.py
python main/batch_evaluate_detectors.py
python main/dp_parameter_study.py
python demo/demo_dp_small_example.py
```

The first command generates per-record feature CSVs for available `.hea` records. The detector batch command compares the adaptive and XQRS detectors with expert beat annotations. The parameter study evaluates different DP switch penalties and rate-cost scales. The small DP demo uses a hand-made sequence and does not require the dataset.

## Automated tests

Run the whole suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

The suite currently has 107 tests and takes about 15 seconds (`python -m pytest tests` also works). The integration and peak-validation tests need the MIT-BIH records and annotations in `dataset/`; the integration test may build `results/dp_input/ecg_feature_windows.csv` if it is missing. Without the dataset, run the part that does not need it:

```powershell
python -m unittest tests.test_dp_algorithm tests.test_ecg
```

(`tests/test_ecg.py` skips its dataset-backed tests automatically.)

| File | What it checks |
|---|---|
| `test_dp_algorithm.py` | DP mathematics: observation and transition costs, Viterbi against a brute-force search on 200 random problems, base case and recurrence by hand, edge cases (single window, NaN windows, huge penalty), independent per-record decoding. |
| `test_integration.py` (dataset) | The DP input CSV is clean and chronological, features match the per-record feature CSVs, one state per window, records are decoded independently, no expert label reaches the DP. |
| `test_peak_detection.py` | Synthetic-signal checks of the adaptive detector: output type, bounds, ordering, refractory spacing, two-channel input. |
| `test_peak_validation.py` (dataset) | Adaptive detections validated against the expert annotations. |
| `test_ecg.py` | Edge cases and error handling (flat, empty, NaN and too-short signals, bad channel or sampling rate, amplitude scaling, polarity, 40-180 bpm, T-waves with noise), feature extraction, loader errors, further DP edge cases and a comparison of different parameters, an end-to-end synthetic ECG with known Normal, Tachycardia, Normal, Bradycardia episodes, detector and DP versus the expert annotations (dataset), the `main.py` application and its command line, and agreement between the GUI backend and the DP. |

## Project structure and Python files

### Root

- `export_all_adaptive.py` — processes every `.hea` record found in `dataset/` through the feature pipeline and writes per-record feature CSVs.
- `requirements.txt` — all dependencies (includes `requirements_gui.txt` and adds `wfdb` and `scipy`).
- `requirements_gui.txt` — pinned-range GUI and common Python dependencies.
- `docs/` — `MEMBER2_DP_REPORT.md` (audit of the project, the DP formulation, evaluation and testing report) and `README_DP.md` (short guide to the DP scripts).

### `src/` — ECG processing, feature extraction, DP, and evaluation

- `abnormality_scoring.py` — state IDs/names, DP parameters, heart-rate selection, observation and transition costs, and the independent threshold baseline.
- `backtracking.py` — recovers and prints the optimal state sequence from DP back-pointers.
- `dp_algorithm.py` — Viterbi tables, single-record decoding, and independent per-record classification.
- `dp_evaluation.py` — confusion matrix, per-class metrics, accuracy, macro-F1, and state-change counts.
- `dp_input.py` — builds chronological, time-indexed feature windows for DP input.
- `ecg_loader.py` — loads MIT-BIH records from `dataset/` through WFDB.
- `feature_extraction.py` — computes RR and heart-rate features over non-overlapping windows.
- `peak_detection.py` — adaptive and search-back R-peak detectors, WFDB XQRS, and a compatibility wrapper.
- `pipeline.py` — runs the single-record adaptive detection and feature-saving pipeline.
- `preprocessing.py` — standalone Butterworth high-pass/low-pass preprocessing helper; not called by the current primary pipeline.
- `reference_labels.py` — derives evaluation-only window labels from expert beat annotations.
- `results_saver.py` — writes `adaptive_features_<record_id>.csv` files.
- `visualization.py` — saves DP state, confusion-matrix, cost-table, and parameter-study figures.

### `main/` — command-line entry points, configuration, and studies

- `batch_evaluate_detectors.py` — compares adaptive and XQRS peak detection over available records and writes detector metrics.
- `compare_detectors.py` — compares the number of adaptive and XQRS peaks on record 228.
- `config.py` — central project, dataset, result, DP input/output, and default-parameter paths.
- `diagnose_adaptive_detector.py` — creates diagnostic plots for selected records where XQRS errors are being investigated.
- `dp_parameter_study.py` — sweeps DP switch penalties and rate-cost scales, saves a CSV, and plots the results.
- `evaluate_detectors.py` — evaluates adaptive and XQRS detections against expert annotations for a configured record list and writes `detector_comparison.csv`.
- `inspect_record208_missed.py` — investigates XQRS misses against expert beat annotations for record 208.
- `main.py` — command-line analysis of one or more records (features, DP, rhythm episodes, comparison with the expert beats) and `--gui` to open the desktop GUI.
- `run_dp.py` — DP input creation/loading, classification, reference-based evaluation, CSV outputs, and plots.

### `gui/` — CardioInsight PySide6 desktop application

- `__init__.py` — GUI package metadata.
- `app.py` — main window, navigation, shared application state, and page coordination.
- `backend_adapter.py` — connects GUI inputs to the ECG/DP backend and normalizes results for the pages.
- `backtracking_page.py` — displays the selected DP path and predecessor/backtracking details.
- `dashboard_page.py` — overview of application status, active input, and summary metrics.
- `dp_analysis_page.py` — displays DP window scores, predecessors, and selected states.
- `export_report.py` — GUI CSV and PDF report export.
- `main.py` — Qt application launch entry point.
- `results_page.py` — classification summaries, state counts, and abnormal-window results.
- `theme.py` — application theme, reusable widgets, and Matplotlib styling helpers.
- `upload_page.py` — CSV or MIT-BIH input selection, preview, DP parameters, and analysis launch.
- `visualization_page.py` — ECG, detected peaks, and DP results visualization.

### `demo/` — focused demonstrations

- `demo_dp_small_example.py` — hand-made sequence showing DP costs, table, backtracking, CSV, and figure.
- `demo_evaluate_peaks.py` — peak-evaluation example for a single record.
- `demo_features_extraction.py` — demonstration of ECG feature extraction.
- `demo_inspect_annotations.py` — inspects MIT-BIH annotation symbols.
- `demo_load_ecg.py` — demonstrates loading and inspecting a record.
- `demo_peak_detection.py` — demonstrates R-peak detection.
- `demo_preprocessing.py` — demonstrates ECG filtering.

### `tests/` — automated checks

- `test_dp_algorithm.py` — unit tests for state costs, transitions, Viterbi, backtracking, and per-record classification.
- `test_integration.py` — dataset-backed checks for feature alignment, DP output, annotation-derived evaluation, and no label leakage.
- `test_peak_detection.py` — synthetic-signal checks for adaptive detector output and refractory spacing.
- `test_peak_validation.py` — dataset-backed validation of adaptive detections against expert annotations.
- `test_ecg.py` — edge cases, error handling, end-to-end synthetic ECG, reference comparison, and tests of `main.py` and the GUI backend (see Automated tests).

## CSV outputs and results

CSV files in `results/` are project outputs and are intentionally **not** excluded by `.gitignore`.

- `results/adaptive_features_<record_id>.csv` — one row per feature window, with record ID, sampling rate, window number, RR/heart-rate statistics, and successive-RR difference. The project currently contains 52 root-level results CSV files, including these per-record files and detector-evaluation outputs.
- `results/batch_detector_evaluation.csv` — per-record adaptive/XQRS detector counts and precision, sensitivity, and F1 at 150 ms and 75 ms tolerances. `batch_detector_evaluation_BEFORE.csv` is a preserved earlier result snapshot.
- `results/detector_comparison.csv` — per-record detector comparison metrics from `main/evaluate_detectors.py`.
- `results/xqrs_evaluation.csv` — existing per-record XQRS TP/FP/FN and precision, sensitivity, and F1 results; no writer for this file was found in the current Python scripts.
- `results/dp_input/ecg_feature_windows.csv` — combined chronological feature windows with sample/time boundaries for DP processing.
- `results/dp_output/dp_predictions.csv` — per-window DP and independent-threshold predictions.
- `results/dp_output/dp_evaluation_windows.csv` — predictions joined to the derived reference labels and window-level evaluation fields.
- `results/dp_output/dp_evaluation_summary.csv`, `dp_evaluation_per_class.csv`, `dp_evaluation_per_record.csv`, and `dp_confusion_matrix.csv` — aggregate and detailed classification metrics.
- `results/dp_output/dp_parameter_study.csv` — sensitivity-study metrics for DP parameter settings.
- `results/dp_output/figures/` — state, confusion-matrix and parameter-study plots, the small-example DP table (PNG and CSV), and `dp_tables_by_record/` with the first 15 windows of each record's DP table (written by `run_dp.py`).
- `results/dp_output/analysis/record_<id>_states.csv` and `.png` — written by `python main/main.py <id>`: per-window predictions, heart rate and reference columns, and the states figure.

The GUI's CSV and PDF reports are saved to the location selected in its export dialog.

## Key results

Final run on the 48 records with the default parameters (switch penalty 1.0, sigma 5 bpm). Details and caveats are in `docs/MEMBER2_DP_REPORT.md`. R-peak detection and rhythm-state classification are evaluated separately.

| R-peak detection (150 ms tolerance, 109,494 expert beats) | Precision | Sensitivity | F1 |
|---|---:|---:|---:|
| Adaptive detector | 99.02 % | 99.81 % | 99.42 % |
| WFDB XQRS | 99.30 % | 99.19 % | 99.24 % |

| Rhythm states vs the expert-beat reference | Windows | Accuracy | State changes |
|---|---:|---:|---:|
| DP, all labelled windows | 10,973 | 94.37 % | 260 |
| Threshold on each window (no DP) | 10,973 | 97.94 % | 918 |
| DP, clear-cut windows only | 7,128 | 99.07 % | 96 |
| Threshold, clear-cut windows only | 7,128 | 99.16 % | 122 |

Against this reference the DP is not more accurate than thresholding each window: it agrees less on windows whose heart rate sits near 60 or 100 bpm, where it keeps one state instead of flipping. What it provides is a state sequence that changes about 72 % less often (260 versus 918 changes) while matching the threshold on clear-cut windows.

## Limitations and future improvements

- The three states are based on heart-rate thresholds only; they do not detect or diagnose specific arrhythmias.
- The evaluation reference is derived from expert beat positions using the same rate thresholds as the classifier. It is not an independent clinical rhythm label, and ambiguous or borderline windows can limit interpretation.
- Record 114 still does not reach the expected detection results with the accepted threshold factor of 0.12.
- R-peak detection and feature windows can be affected by noise, artifacts, false detections, missed beats, or the choice of ECG lead.
- The DP parameters are manually configured; the parameter study is a sensitivity analysis, not model training or independent clinical validation.
- Records 207, 108, 105 and 114 still contain false detections 200-300 ms apart (noise and T-waves). They inflate the heart rate and lower the DP agreement for those records (for example record 108); they are kept in all results.
- The analysis is offline: the filters are zero-phase and the detector's start-up levels use the whole record, so this is a retrospective analysis, not a real-time monitor.
- The MIT-BIH dataset is not distributed with the project and must be obtained separately.

Possible next steps include validating against independently annotated rhythm episodes, improving signal-quality and artifact handling, benchmarking detector and DP parameters on held-out data, and adding broader rhythm categories.
