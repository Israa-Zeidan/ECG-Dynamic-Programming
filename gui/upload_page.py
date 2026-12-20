"""Upload ECG page supporting CSV files and local MIT-BIH records (PySide6).

Validates CSV files in a daemon background thread, displays an 8-row scrollable
preview table, discovers ``dataset/*.hea`` records, validates DP parameters, and
executes :func:`gui.backend_adapter.run_analysis` safely via Qt signals.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import (
    BackendNotConnectedError,
    DATASET_DIR,
    DEFAULT_DP_PARAMS,
    DEFAULT_HR_SOURCES,
    discover_mitbih_records,
    run_analysis,
    validate_and_preview_csv,
    validate_dp_params,
)
from gui.theme import (
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    PillBadge,
    StatusBanner,
    make_button,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp

_NO_RECORDS_OPTION = "No *.hea records found"


class UploadPage(QScrollArea):
    """Input selection, CSV preview, DP parameter entry, and analysis runner."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._is_busy: bool = False
        self._mode: str = "csv"
        self._mitbih_records: List[str] = []

        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(18, 18, 18, 18)
        self._layout.setSpacing(14)

        self._build_banner()
        self._build_source_card()
        self._build_params_card()
        self._build_preview_card()
        self._layout.addStretch(1)

        self.setWidget(content)
        self._refresh_mitbih_list()
        self._sync_mode_panels()
        self.on_state_changed()

    # ------------------------------------------------------------------
    # Layout Builders
    # ------------------------------------------------------------------
    def _build_banner(self) -> None:
        self._banner = StatusBanner(
            kind="info",
            title="Select an ECG Input",
            message=(
                "Upload a CSV file (feature windows or exported ECG signal) or choose "
                "a local MIT-BIH record from proj2/dataset/."
            ),
            dismissible=True,
        )
        self._layout.addWidget(self._banner)

    def _build_source_card(self) -> None:
        card = make_card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(12)

        top = QHBoxLayout()
        top.addWidget(make_label("1. Input Source", size=13, bold=True))
        top.addStretch(1)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)

        self._csv_mode_btn = QPushButton("Upload CSV File")
        self._csv_mode_btn.setObjectName("SegmentButton")
        self._csv_mode_btn.setCheckable(True)
        self._csv_mode_btn.setChecked(True)
        self._csv_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._mit_mode_btn = QPushButton("Select MIT-BIH Record")
        self._mit_mode_btn.setObjectName("SegmentButton")
        self._mit_mode_btn.setCheckable(True)
        self._mit_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._mode_group.addButton(self._csv_mode_btn)
        self._mode_group.addButton(self._mit_mode_btn)
        self._csv_mode_btn.clicked.connect(lambda: self._on_mode_changed("csv"))
        self._mit_mode_btn.clicked.connect(lambda: self._on_mode_changed("mitbih"))

        top.addWidget(self._csv_mode_btn)
        top.addWidget(self._mit_mode_btn)
        lay.addLayout(top)

        # CSV Panel
        self._csv_panel = QWidget()
        c_lay = QVBoxLayout(self._csv_panel)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(6)

        bar = make_card(sub=True)
        b_lay = QHBoxLayout(bar)
        b_lay.setContentsMargins(12, 10, 10, 10)
        b_lay.setSpacing(8)

        self._csv_path_lbl = make_label("No CSV file selected", color=TEXT_MUTED, size=11)
        b_lay.addWidget(self._csv_path_lbl, 1)

        self._clear_btn = make_button("Clear", on_click=self._clear_csv, min_width=70)
        self._clear_btn.setEnabled(False)
        b_lay.addWidget(self._clear_btn)

        self._browse_btn = make_button(
            "Browse CSV File", primary=True, on_click=self._browse_csv, min_width=136
        )
        b_lay.addWidget(self._browse_btn)
        c_lay.addWidget(bar)

        c_lay.addWidget(
            make_label(
                "Supported inputs include ecg_feature_windows.csv or exported signal CSVs. "
                "All files are selectable so non-CSV validation can be verified.",
                color=TEXT_MUTED,
                size=10,
                wrap=True,
            )
        )
        lay.addWidget(self._csv_panel)

        # MIT-BIH Panel
        self._mit_panel = QWidget()
        m_lay = QVBoxLayout(self._mit_panel)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(6)

        m_row = QHBoxLayout()
        m_row.setSpacing(8)
        m_row.addWidget(make_label("MIT-BIH Record ID:", size=11, bold=True))

        self._record_combo = QComboBox()
        self._record_combo.addItem(_NO_RECORDS_OPTION)
        self._record_combo.currentTextChanged.connect(self._on_record_selected)
        m_row.addWidget(self._record_combo, 1)

        self._refresh_btn = make_button("Refresh", on_click=self._refresh_mitbih_list, min_width=92)
        m_row.addWidget(self._refresh_btn)
        m_lay.addLayout(m_row)

        self._mit_hint_lbl = make_label("", color=TEXT_SECONDARY, size=10, wrap=True)
        m_lay.addWidget(self._mit_hint_lbl)
        lay.addWidget(self._mit_panel)

        self._layout.addWidget(card)

    def _build_params_card(self) -> None:
        card = make_card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(12)

        lay.addWidget(
            make_label("2. Dynamic Programming Parameters (3-State Viterbi)", size=13, bold=True)
        )

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)

        # switch_penalty (lambda)
        grid.addWidget(make_label("Switch Penalty (λ)", color=TEXT_SECONDARY, size=10, bold=True), 0, 0)
        self._lambda_input = QLineEdit(str(DEFAULT_DP_PARAMS["switch_penalty"]))
        grid.addWidget(self._lambda_input, 1, 0)
        grid.addWidget(make_label("Non-negative float (≥ 0.0)", color=TEXT_MUTED, size=9), 2, 0)

        # sigma_bpm (sigma)
        grid.addWidget(make_label("Sigma BPM (σ)", color=TEXT_SECONDARY, size=10, bold=True), 0, 1)
        self._sigma_input = QLineEdit(str(DEFAULT_DP_PARAMS["sigma_bpm"]))
        grid.addWidget(self._sigma_input, 1, 1)
        grid.addWidget(make_label("Positive float (> 0.0)", color=TEXT_MUTED, size=9), 2, 1)

        # hr_source
        grid.addWidget(
            make_label("Heart Rate Source (hr_source)", color=TEXT_SECONDARY, size=10, bold=True), 0, 2
        )
        self._hr_combo = QComboBox()
        self._hr_combo.addItems(list(DEFAULT_HR_SOURCES))
        self._hr_combo.setCurrentText(str(DEFAULT_DP_PARAMS["hr_source"]))
        grid.addWidget(self._hr_combo, 1, 2)
        grid.addWidget(make_label("Passed to Member 2 DPParams", color=TEXT_MUTED, size=9), 2, 2)

        for c in range(3):
            grid.setColumnStretch(c, 1)
        lay.addLayout(grid)

        # Action Bar
        action_bar = make_card(sub=True)
        a_lay = QHBoxLayout(action_bar)
        a_lay.setContentsMargins(12, 10, 12, 10)
        a_lay.setSpacing(12)

        self._analyze_btn = make_button(
            "Analyze ECG", primary=True, on_click=self._on_analyze_clicked, min_width=148
        )
        a_lay.addWidget(self._analyze_btn)

        p_col = QVBoxLayout()
        p_col.setSpacing(4)
        self._progress_lbl = make_label(
            "Ready to validate parameters and run analysis.",
            color=TEXT_SECONDARY,
            size=10,
        )
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)  # indeterminate spinner
        self._progress_bar.setFixedHeight(7)
        self._progress_bar.setVisible(False)
        p_col.addWidget(self._progress_lbl)
        p_col.addWidget(self._progress_bar)
        a_lay.addLayout(p_col, 1)

        self._reset_btn = make_button("Reset Defaults", on_click=self._reset_params, min_width=116)
        a_lay.addWidget(self._reset_btn)
        lay.addWidget(action_bar)

        self._layout.addWidget(card)

    def _build_preview_card(self) -> None:
        card = make_card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(make_label("3. CSV Preview (First 8 Rows)", size=13, bold=True))
        head.addStretch(1)
        self._size_pill = PillBadge("Size: —", font_size=10)
        self._rows_pill = PillBadge("Rows: —", font_size=10)
        self._cols_pill = PillBadge("Cols: —", font_size=10)
        head.addWidget(self._size_pill)
        head.addWidget(self._rows_pill)
        head.addWidget(self._cols_pill)
        lay.addLayout(head)

        self._meta_line = make_label("", color=TEXT_MUTED, size=10, mono=True)
        lay.addWidget(self._meta_line)

        self._preview_empty = EmptyStateWidget(
            title="Awaiting CSV file",
            message=(
                "Click 'Browse CSV File' above to inspect column names, row count, "
                "file size, and the first 8 rows before running analysis."
            ),
            glyph="▦",
            sub=True,
            min_height=200,
        )
        lay.addWidget(self._preview_empty)

        self._table = QTableWidget()
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(240)
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._table.setVisible(False)
        lay.addWidget(self._table)

        self._layout.addWidget(card)

    # ------------------------------------------------------------------
    # Mode & MIT-BIH Discovery
    # ------------------------------------------------------------------
    def _on_mode_changed(self, mode: str) -> None:
        self._mode = mode
        self._sync_mode_panels()
        if mode == "csv":
            preview = self.app.state_store.csv_preview
            if preview and preview.get("is_valid"):
                self.app.update_state(
                    selected_source_type="csv",
                    selected_source_value=str(preview.get("path", "")),
                    status="CSV Ready",
                    status_detail=str(preview.get("filename", "")),
                )
            else:
                self.app.update_state(
                    selected_source_type="csv",
                    selected_source_value=None,
                    status="No Data" if self.app.state_store.analysis_result is None else self.app.state_store.status,
                )
        else:
            rec = self._record_combo.currentText()
            if rec and rec != _NO_RECORDS_OPTION:
                self.app.update_state(
                    selected_source_type="mitbih",
                    selected_source_value=rec,
                    status="Record Ready" if self.app.state_store.analysis_result is None else self.app.state_store.status,
                    status_detail=f"MIT-BIH record {rec}",
                )
            else:
                self.app.update_state(
                    selected_source_type="mitbih",
                    selected_source_value=None,
                    status="No Data" if self.app.state_store.analysis_result is None else self.app.state_store.status,
                )

    def _sync_mode_panels(self) -> None:
        self._csv_panel.setVisible(self._mode == "csv")
        self._mit_panel.setVisible(self._mode == "mitbih")

    def _refresh_mitbih_list(self) -> None:
        records = discover_mitbih_records(DATASET_DIR)
        self._mitbih_records = records
        self._record_combo.blockSignals(True)
        self._record_combo.clear()
        if records:
            self._record_combo.addItems(records)
            self._record_combo.setEnabled(True)
            self._mit_hint_lbl.setText(f"Found {len(records)} MIT-BIH record(s) in {DATASET_DIR}.")
            self._mit_hint_lbl.setStyleSheet("color: #5EEAD4; background: transparent; border: none;")
        else:
            self._record_combo.addItem(_NO_RECORDS_OPTION)
            self._record_combo.setEnabled(False)
            self._mit_hint_lbl.setText(
                f"No *.hea files found in {DATASET_DIR}. Place MIT-BIH header/signal "
                "files there and click Refresh, or switch to Upload CSV File."
            )
            self._mit_hint_lbl.setStyleSheet("color: #FCD34D; background: transparent; border: none;")
        self._record_combo.blockSignals(False)
        if self._mode == "mitbih":
            self._on_mode_changed("mitbih")

    def _on_record_selected(self, record_id: str) -> None:
        if self._mode == "mitbih" and record_id and record_id != _NO_RECORDS_OPTION:
            self.app.update_state(
                selected_source_type="mitbih",
                selected_source_value=record_id,
                status="Record Ready",
                status_detail=f"MIT-BIH record {record_id}",
            )
            self._show_banner(
                "info",
                f"MIT-BIH Record {record_id} Selected",
                "Configure DP parameters below and click 'Analyze ECG' when ready.",
            )

    # ------------------------------------------------------------------
    # CSV Browse & Background Validation
    # ------------------------------------------------------------------
    def _browse_csv(self) -> None:
        if self._is_busy:
            return
        selected, _flt = QFileDialog.getOpenFileName(
            self,
            "Select ECG CSV File",
            "",
            "All Files (*);;CSV Files (*.csv)",
        )
        if not selected:
            return

        self._set_busy(True, "Validating CSV file...")

        def _worker() -> None:
            preview = validate_and_preview_csv(selected, preview_rows=8)
            self.app.run_on_ui(lambda: self._on_csv_validated(preview))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_csv_validated(self, preview: Dict[str, Any]) -> None:
        self._set_busy(False, "Validation complete.")
        if not preview.get("is_valid"):
            self._show_banner(
                "error",
                f"Invalid CSV File: {preview.get('filename', '')}",
                str(preview.get("error") or "The selected file could not be loaded."),
            )
            self._progress_lbl.setText("CSV validation failed — see banner above.")
            return

        self.app.update_state(
            csv_preview=preview,
            selected_source_type="csv",
            selected_source_value=str(preview.get("path", "")),
            status="CSV Ready",
            status_detail=f"{preview.get('filename')} ({preview.get('row_count')} rows)",
        )
        self._populate_preview_table(preview)
        self._show_banner(
            "success",
            "CSV Loaded & Validated",
            (
                f"{preview['filename']} ({preview['size_kb']:.2f} KB · "
                f"{preview['row_count']:,} rows × {preview['col_count']} columns · "
                f"encoding: {preview['encoding']})."
            ),
        )
        self._progress_lbl.setText("CSV ready. Click 'Analyze ECG' to run.")

    def _clear_csv(self) -> None:
        self.app.update_state(
            csv_preview=None,
            selected_source_value=None if self._mode == "csv" else self.app.state_store.selected_source_value,
            status="No Data" if self.app.state_store.analysis_result is None else self.app.state_store.status,
            status_detail="",
        )
        self._populate_preview_table(None)
        self._show_banner(
            "info",
            "CSV Cleared",
            "Select another CSV file or switch to MIT-BIH record mode.",
        )

    def _populate_preview_table(self, preview: Optional[Dict[str, Any]]) -> None:
        self._table.clear()
        self._table.setRowCount(0)
        self._table.setColumnCount(0)

        if not preview or not preview.get("is_valid") or preview.get("preview_df") is None:
            self._table.setVisible(False)
            self._preview_empty.setVisible(True)
            self._meta_line.setText("")
            self._size_pill.setText("Size: —")
            self._rows_pill.setText("Rows: —")
            self._cols_pill.setText("Cols: —")
            return

        df: pd.DataFrame = preview["preview_df"]
        cols = [str(c) for c in preview.get("columns", list(df.columns))]

        self._preview_empty.setVisible(False)
        self._table.setVisible(True)
        self._meta_line.setText(
            f"File: {preview.get('filename', '')}   |   "
            f"Showing {len(df)} of {preview.get('row_count', 0):,} row(s)   |   "
            f"Encoding: {preview.get('encoding', 'utf-8')}"
        )
        self._size_pill.setText(f"Size: {preview.get('size_kb', 0.0):.2f} KB")
        self._rows_pill.setText(f"Rows: {preview.get('row_count', 0):,}")
        self._cols_pill.setText(f"Cols: {preview.get('col_count', 0)}")

        self._table.setColumnCount(len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.setRowCount(len(df))

        for r_idx, row_vals in enumerate(df.itertuples(index=False, name=None)):
            for c_idx, val in enumerate(row_vals):
                txt = "" if pd.isna(val) else (f"{val:.6g}" if isinstance(val, float) else str(val))
                self._table.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        self._table.resizeColumnsToContents()
        for c_idx in range(len(cols)):
            w = self._table.columnWidth(c_idx)
            self._table.setColumnWidth(c_idx, max(100, min(220, w + 18)))

    # ------------------------------------------------------------------
    # DP Parameters & Background Analysis Runner
    # ------------------------------------------------------------------
    def _reset_params(self) -> None:
        self._lambda_input.setText(str(DEFAULT_DP_PARAMS["switch_penalty"]))
        self._sigma_input.setText(str(DEFAULT_DP_PARAMS["sigma_bpm"]))
        self._hr_combo.setCurrentText(str(DEFAULT_DP_PARAMS["hr_source"]))
        self.app.update_state(dp_params=dict(DEFAULT_DP_PARAMS))
        self._progress_lbl.setText("DP parameters reset to defaults.")

    def _on_analyze_clicked(self) -> None:
        if self._is_busy:
            return
        try:
            params = validate_dp_params(
                {
                    "switch_penalty": self._lambda_input.text().strip(),
                    "sigma_bpm": self._sigma_input.text().strip(),
                    "hr_source": self._hr_combo.currentText().strip(),
                }
            )
        except ValueError as exc:
            self._show_banner("error", "Invalid DP Parameters", str(exc))
            return

        self.app.update_state(dp_params=params)

        if self._mode == "csv":
            preview = self.app.state_store.csv_preview
            source_value = (
                str(preview.get("path", "")) if preview and preview.get("is_valid") else ""
            )
            if not source_value:
                self._show_banner(
                    "error",
                    "No CSV File Loaded",
                    "Please browse and validate a CSV file before clicking 'Analyze ECG'.",
                )
                return
            source_type = "csv"
        else:
            rec = self._record_combo.currentText()
            if not rec or rec == _NO_RECORDS_OPTION:
                self._show_banner(
                    "error",
                    "No MIT-BIH Record Available",
                    f"No *.hea files found in {DATASET_DIR}. Place records there or upload a CSV.",
                )
                return
            source_type = "mitbih"
            source_value = rec

        self._set_busy(True, "Running ECG & 3-state DP analysis...")
        self.app.set_status("Running", f"Analyzing {source_value}")

        def _worker() -> None:
            try:
                result = run_analysis(source_type, source_value, params)
            except BackendNotConnectedError as exc:
                self.app.run_on_ui(lambda e=exc: self._on_backend_pending(e))
            except ValueError as exc:
                self.app.run_on_ui(lambda e=exc: self._on_analysis_error("Validation Error", str(e)))
            except Exception as exc:
                self.app.run_on_ui(lambda e=exc: self._on_analysis_error("Analysis Failed", str(e)))
            else:
                self.app.run_on_ui(lambda r=result: self._on_analysis_success(r))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_backend_pending(self, error: BackendNotConnectedError) -> None:
        self._set_busy(False, "Backend Pending — CSV preview preserved.")
        self.app.set_status("Backend Pending", "Waiting for Member 1 & 2 modules")
        self._show_banner("warning", "Backend Pending", str(error))

    def _on_analysis_error(self, title: str, message: str) -> None:
        self._set_busy(False, f"{title}.")
        self.app.set_status("Error", message)
        self._show_banner("error", title, message)

    def _on_analysis_success(self, result: Any) -> None:
        self._set_busy(False, "Analysis complete.")
        self.app.update_state(
            analysis_result=result,
            status="Complete",
            status_detail=f"Completed {result.analysis_date}",
        )
        self._show_banner(
            "success",
            "Analysis Complete",
            f"Completed analysis for {result.display_source}.",
        )

    def _set_busy(self, busy: bool, message: str) -> None:
        self._is_busy = busy
        self._analyze_btn.setEnabled(not busy)
        self._browse_btn.setEnabled(not busy)
        self._reset_btn.setEnabled(not busy)
        self._progress_lbl.setText(message)
        self._progress_bar.setVisible(busy)

    def _show_banner(self, kind: str, title: str, message: str) -> None:
        self._banner.set_content(kind, title, message)
        self._banner.setVisible(True)

    def on_state_changed(self) -> None:
        preview = self.app.state_store.csv_preview
        if preview and preview.get("is_valid"):
            self._csv_path_lbl.setText(str(preview.get("path", preview.get("filename", ""))))
            self._csv_path_lbl.setStyleSheet(
                f"color: {TEXT_PRIMARY}; background: transparent; border: none;"
            )
            self._clear_btn.setEnabled(True)
        else:
            self._csv_path_lbl.setText("No CSV file selected")
            self._csv_path_lbl.setStyleSheet(
                f"color: {TEXT_MUTED}; background: transparent; border: none;"
            )
            self._clear_btn.setEnabled(False)