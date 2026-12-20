"""3-State Window-Based Viterbi DP Analysis table page (PySide6).

Displays per-window DP scores for all 3 states, predecessor backpointers,
selected winning states, sample ranges, and OK / N/A status with filtering and
jump-to-window navigation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import DEFAULT_STATE_NAMES
from gui.theme import (
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    PillBadge,
    StatusBanner,
    get_state_color,
    get_state_soft_bg,
    make_button,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp


def _fmt_score(value: Any) -> str:
    if value is None or pd.isna(value):
        return "—"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_int(value: Any) -> str:
    if value is None or pd.isna(value):
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _is_row_na(row: Any) -> bool:
    raw_flag = getattr(row, "is_na", False)
    if raw_flag is not None and not (isinstance(raw_flag, float) and pd.isna(raw_flag)):
        if isinstance(raw_flag, bool) and raw_flag:
            return True
        if not isinstance(raw_flag, bool) and str(raw_flag).strip().lower() in ("true", "1", "yes", "na", "n/a"):
            return True
    sel = getattr(row, "selected_state", None)
    return sel is None or pd.isna(sel)


class DPAnalysisPage(QWidget):
    """Filterable, color-coded 3-state Viterbi DP table viewer."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self._state_names: List[str] = list(DEFAULT_STATE_NAMES)
        self._window_row_map: Dict[str, int] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        # Explanation & legend card
        info_card = make_card()
        i_lay = QVBoxLayout(info_card)
        i_lay.setContentsMargins(16, 12, 16, 12)
        i_lay.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(
            make_label("3-State Window-Based Viterbi Dynamic Programming", size=13, bold=True)
        )
        head.addStretch(1)
        self._params_pill = PillBadge("λ = 2.0  |  σ = 5.0  |  HR: mean_rr", font_size=10)
        head.addWidget(self._params_pill)
        i_lay.addLayout(head)

        i_lay.addWidget(
            make_label(
                "Each row represents an ECG feature window indexed chronologically. "
                "Viterbi DP scores all 3 states using switch penalty (λ), sigma BPM (σ), "
                "and HR source, storing the winning predecessor backpointer.",
                color=TEXT_SECONDARY,
                size=10,
                wrap=True,
            )
        )

        legend = QHBoxLayout()
        legend.setSpacing(8)
        self._legend_badges: List[PillBadge] = []
        for idx in range(3):
            b = PillBadge(
                f"●  State {idx}",
                fg_color=get_state_soft_bg(idx),
                border_color=get_state_color(idx),
                text_color=get_state_color(idx),
                font_size=10,
            )
            legend.addWidget(b)
            self._legend_badges.append(b)
        legend.addWidget(
            PillBadge(
                "●  N/A / Unlabelled",
                fg_color=get_state_soft_bg(None),
                border_color=get_state_color(None),
                text_color=get_state_color(None),
                font_size=10,
            )
        )
        legend.addStretch(1)
        i_lay.addLayout(legend)
        root.addWidget(info_card)

        # Filter bar
        filter_card = make_card()
        f_lay = QHBoxLayout(filter_card)

        # DP table type selector
        f_lay.addWidget(
            make_label("Table:", color=TEXT_SECONDARY, size=11, bold=True)
        )

        self._table_mode_combo = QComboBox()
        self._table_mode_combo.addItems([
            "DP Cost Table (D)",
            "Backpointer Table (B)",
        ])
        self._table_mode_combo.setMinimumWidth(170)
        self._table_mode_combo.currentTextChanged.connect(self._populate_table)
        f_lay.addWidget(self._table_mode_combo)
        
        f_lay.setContentsMargins(14, 10, 14, 10)
        f_lay.setSpacing(10)

        self._hide_na_cb = QCheckBox("Hide N/A / Unlabelled rows")
        self._hide_na_cb.toggled.connect(self._populate_table)
        f_lay.addWidget(self._hide_na_cb)

        f_lay.addWidget(make_label("State:", color=TEXT_SECONDARY, size=11, bold=True))
        self._state_combo = QComboBox()
        self._state_combo.addItems(["All", *DEFAULT_STATE_NAMES])
        self._state_combo.setMinimumWidth(130)
        self._state_combo.currentTextChanged.connect(self._populate_table)
        f_lay.addWidget(self._state_combo)

        f_lay.addWidget(make_label("Window #:", color=TEXT_SECONDARY, size=11, bold=True))
        self._jump_input = QLineEdit()
        self._jump_input.setFixedWidth(84)
        self._jump_input.setPlaceholderText("e.g. 12")
        self._jump_input.returnPressed.connect(self._jump_to_window)
        f_lay.addWidget(self._jump_input)

        f_lay.addWidget(make_button("Jump", primary=True, on_click=self._jump_to_window))
        f_lay.addWidget(make_button("Reset", on_click=self._reset_filters))
        f_lay.addStretch(1)

        self._count_pill = PillBadge("0 windows", font_size=10)
        f_lay.addWidget(self._count_pill)
        root.addWidget(filter_card)

        self._notice_banner = StatusBanner(kind="warning", dismissible=True)
        self._notice_banner.setVisible(False)
        root.addWidget(self._notice_banner)

        # Empty state + table
        self._empty_state = EmptyStateWidget(
            title="Awaiting DP Score Table",
            message=(
                "No 3-state Viterbi DP table is available yet. Once Members 1 & 2 "
                "expose per-window scores and predecessor links, every window will appear here."
            ),
            glyph="▦",
            min_height=260,
        )
        root.addWidget(self._empty_state, 1)

        self._table = QTableWidget(0, 8)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setVisible(False)
        self._table.setHorizontalHeaderLabels(
            [
                "Window Index",
                "Start–End (samples)",
                "Score [State 0]",
                "Score [State 1]",
                "Score [State 2]",
                "Predecessor",
                "Selected State",
                "Status",
            ]
        )
        root.addWidget(self._table, 1)

        self.on_state_changed()

    def on_state_changed(self) -> None:
        result = self.app.state_store.analysis_result
        params = result.params if result is not None else self.app.state_store.dp_params
        self._params_pill.setText(
            f"λ = {params.get('switch_penalty', 2.0)}  |  "
            f"σ = {params.get('sigma_bpm', 5.0)}  |  "
            f"HR: {params.get('hr_source', 'mean_rr')}"
        )

        self._state_names = (
            list(result.state_names)
            if result is not None and len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        for idx, b in enumerate(self._legend_badges):
            b.setText(f"●  {self._state_names[idx]}")

        headers = [
            "Window Index",
            "Start–End (samples)",
            f"Score [{self._state_names[0]}]",
            f"Score [{self._state_names[1]}]",
            f"Score [{self._state_names[2]}]",
            "Predecessor",
            "Selected State",
            "Status",
        ]
        self._table.setHorizontalHeaderLabels(headers)

        current = self._state_combo.currentText()
        values = ["All", *self._state_names]
        self._state_combo.blockSignals(True)
        self._state_combo.clear()
        self._state_combo.addItems(values)
        self._state_combo.setCurrentText(current if current in values else "All")
        self._state_combo.blockSignals(False)

        self._populate_table()

    
    def _populate_table(self) -> None:
        self._table.setRowCount(0)
        self._window_row_map.clear()

        result = self.app.state_store.analysis_result
        if result is None or result.dp_table is None or result.dp_table.empty:
            self._table.setVisible(False)
            self._empty_state.setVisible(True)
            self._count_pill.setText("0 windows")
            return

        self._empty_state.setVisible(False)
        self._table.setVisible(True)

        df: pd.DataFrame = result.dp_table

        # Choose which matrix to display
        show_backpointers = (
            self._table_mode_combo.currentText() == "Backpointer Table (B)"
        )

        if show_backpointers:
            headers = [
                "Window Index",
                "Start–End (samples)",
                "B [Normal]",
                "B [Tachycardia]",
                "B [Bradycardia]",
                "Selected State",
                "Status",
            ]
            data_columns = [
                "backpointer_0",
                "backpointer_1",
                "backpointer_2",
            ]
        else:
            headers = [
                "Window Index",
                "Start–End (samples)",
                "D [Normal]",
                "D [Tachycardia]",
                "D [Bradycardia]",
                "Predecessor",
                "Selected State",
                "Status",
            ]
            data_columns = [
                "score_0",
                "score_1",
                "score_2",
            ]

        self._table.setColumnCount(len(headers))
        self._table.setHorizontalHeaderLabels(headers)

        hide_na = self._hide_na_cb.isChecked()
        selected_filter = self._state_combo.currentText()

        filter_id: Optional[int] = (
            self._state_names.index(selected_filter)
            if selected_filter != "All" and selected_filter in self._state_names
            else None
        )

        rows_data = []

        for row in df.itertuples(index=False):
            na_row = _is_row_na(row)

            if hide_na and na_row:
                continue

            sel_raw = getattr(row, "selected_state", None)
            state_id = None

            if not na_row and sel_raw is not None and not pd.isna(sel_raw):
                try:
                    state_id = int(sel_raw)
                except (TypeError, ValueError):
                    state_id = None

            if filter_id is not None and state_id != filter_id:
                continue

            win_s = _fmt_int(getattr(row, "window_index", None))
            start_s = _fmt_int(getattr(row, "start_sample", None))
            end_s = _fmt_int(getattr(row, "end_sample", None))

            sample_range = (
                f"{start_s} – {end_s}"
                if start_s != "—" or end_s != "—"
                else "—"
            )

            # Display the selected state's predecessor only in D view
            predecessor_text = "—"

            if not show_backpointers:
                pred_raw = getattr(row, "predecessor", None)

                if pred_raw is not None and not pd.isna(pred_raw):
                    try:
                        p_idx = int(pred_raw)
                        predecessor_text = (
                            self._state_names[p_idx]
                            if 0 <= p_idx < 3
                            else str(p_idx)
                        )
                    except (TypeError, ValueError):
                        predecessor_text = str(pred_raw)

            matrix_values = []

            for column in data_columns:
                value = getattr(row, column, None)

                if show_backpointers:
                    if value is None or pd.isna(value):
                        matrix_values.append("—")
                    else:
                        try:
                            p_idx = int(value)
                            matrix_values.append(
                                self._state_names[p_idx]
                                if 0 <= p_idx < 3
                                else str(p_idx)
                            )
                        except (TypeError, ValueError):
                            matrix_values.append(str(value))
                else:
                    matrix_values.append(_fmt_score(value))

            if state_id is not None and 0 <= state_id < 3:
                selected_text = self._state_names[state_id]
                status_text = "OK"
            else:
                selected_text = "N/A"
                status_text = "N/A"

            if show_backpointers:
                values = (
                    win_s,
                    sample_range,
                    *matrix_values,
                    selected_text,
                    status_text,
                )
            else:
                values = (
                    win_s,
                    sample_range,
                    *matrix_values,
                    predecessor_text,
                    selected_text,
                    status_text,
                )

            rows_data.append((values, state_id, win_s))

        self._table.setRowCount(len(rows_data))

        for row_index, (values, state_id, win_s) in enumerate(rows_data):
            fg = QBrush(QColor(get_state_color(state_id)))
            bg = QBrush(
                QColor(
                    get_state_soft_bg(state_id)
                    if row_index % 2 == 0
                    else "#0F1C36"
                )
            )

            for col_index, text in enumerate(values):
                item = QTableWidgetItem(str(text))

                if col_index in (2, 3, 4):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
                else:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignCenter
                    )

                item.setForeground(
                    fg if col_index in (len(values) - 2, len(values) - 1)
                    else QBrush(QColor(TEXT_PRIMARY))
                )

                item.setBackground(bg)
                self._table.setItem(row_index, col_index, item)

            if win_s != "—":
                self._window_row_map[win_s] = row_index

        self._table.resizeColumnsToContents()

        for col_index in range(self._table.columnCount()):
            self._table.setColumnWidth(
                col_index,
                max(95, self._table.columnWidth(col_index) + 18)
            )

        self._count_pill.setText(
            f"Showing {len(rows_data):,} of {len(df):,} windows"
        )


    def _jump_to_window(self) -> None:
        raw = self._jump_input.text().strip()
        if not raw:
            self._notice_banner.setVisible(False)
            return
        if raw in self._window_row_map:
            row_idx = self._window_row_map[raw]
            self._table.selectRow(row_idx)
            item = self._table.item(row_idx, 0)
            if item is not None:
                self._table.scrollToItem(item)
            self._notice_banner.setVisible(False)
        else:
            self._notice_banner.set_content(
                "warning",
                "Window Not Found",
                f"Window index '{raw}' is not visible under the current filters.",
            )
            self._notice_banner.setVisible(True)

    def _reset_filters(self) -> None:
        self._hide_na_cb.setChecked(False)
        self._state_combo.setCurrentText("All")
        self._jump_input.clear()
        self._notice_banner.setVisible(False)
        self._populate_table()