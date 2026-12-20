"""Classification Results Summary page (PySide6 / QtAgg).

Displays KPI counts synced directly with :func:`compute_state_counts`, a Bar /
Donut chart toggle via Matplotlib ``FigureCanvasQTAgg``, an abnormal windows
table (``selected_state != 0``), and the educational disclaimer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import DEFAULT_STATE_NAMES, compute_state_counts
from gui.theme import (
    ACCENT,
    BG_CARD,
    EDUCATIONAL_DISCLAIMER,
    STATE_0_COLOR,
    STATE_1_COLOR,
    STATE_2_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    KpiCard,
    PillBadge,
    StatusBanner,
    apply_mpl_dark_theme,
    get_state_color,
    get_state_soft_bg,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp


class ResultsPage(QScrollArea):
    """Results summary with per-state KPIs, Bar/Donut chart, and abnormal windows list."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._chart_mode: str = "bar"
        self._kpis: Dict[str, KpiCard] = {}

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        # KPI Row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        specs: Tuple[Tuple[str, str, str, str], ...] = (
            ("total", "Total Windows", "Analyzed DP windows", ACCENT),
            ("state_0", DEFAULT_STATE_NAMES[0], "DP State 0", STATE_0_COLOR),
            ("state_1", DEFAULT_STATE_NAMES[1], "DP State 1", STATE_1_COLOR),
            ("state_2", DEFAULT_STATE_NAMES[2], "DP State 2", STATE_2_COLOR),
            ("avg_hr", "Average HR", "BPM", "#A78BFA"),
        )
        for key, title, sub, color in specs:
            card = KpiCard(title, value="Awaiting data", subtitle=sub, accent_color=color)
            kpi_row.addWidget(card, 1)
            self._kpis[key] = card
        root.addLayout(kpi_row)

        # Middle row: Chart + Abnormal windows table
        mid = QHBoxLayout()
        mid.setSpacing(12)

        chart_card = make_card()
        c_lay = QVBoxLayout(chart_card)
        c_lay.setContentsMargins(14, 12, 14, 14)
        c_lay.setSpacing(8)

        c_head = QHBoxLayout()
        c_head.addWidget(make_label("State Distribution", size=13, bold=True))
        c_head.addStretch(1)

        grp = QButtonGroup(self)
        grp.setExclusive(True)
        self._bar_btn = QPushButton("Bar Chart")
        self._bar_btn.setObjectName("SegmentButton")
        self._bar_btn.setCheckable(True)
        self._bar_btn.setChecked(True)
        self._bar_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._donut_btn = QPushButton("Donut Chart")
        self._donut_btn.setObjectName("SegmentButton")
        self._donut_btn.setCheckable(True)
        self._donut_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        grp.addButton(self._bar_btn)
        grp.addButton(self._donut_btn)
        self._bar_btn.clicked.connect(lambda: self._set_chart_mode("bar"))
        self._donut_btn.clicked.connect(lambda: self._set_chart_mode("donut"))
        c_head.addWidget(self._bar_btn)
        c_head.addWidget(self._donut_btn)
        c_lay.addLayout(c_head)

        self._fig: Optional[Figure] = Figure(figsize=(4.6, 3.3), dpi=100, facecolor=BG_CARD)
        self._ax = self._fig.add_subplot(111)
        apply_mpl_dark_theme(self._fig, self._ax, grid=False)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas.setMinimumHeight(290)
        c_lay.addWidget(self._canvas, 1)

        self._chart_empty = EmptyStateWidget(
            title="Awaiting Distribution Data",
            message="State counts will appear here once DP classification completes.",
            glyph="◔",
            sub=True,
            min_height=280,
        )
        c_lay.addWidget(self._chart_empty, 1)
        mid.addWidget(chart_card, 5)

        abn_card = make_card()
        a_lay = QVBoxLayout(abn_card)
        a_lay.setContentsMargins(14, 12, 14, 14)
        a_lay.setSpacing(8)

        a_head = QHBoxLayout()
        a_head.addWidget(make_label("Abnormal Windows (State ≠ 0)", size=13, bold=True))
        a_head.addStretch(1)
        self._abn_pill = PillBadge("0 windows", font_size=10)
        a_head.addWidget(self._abn_pill)
        a_lay.addLayout(a_head)

        self._abn_empty = EmptyStateWidget(
            title="Awaiting Results",
            message="Every window classified outside State 0 will be listed here.",
            glyph="○",
            sub=True,
            min_height=280,
        )
        a_lay.addWidget(self._abn_empty, 1)

        self._table = QTableWidget(0, 4)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setHorizontalHeaderLabels(
            ["Window", "Start–End (samples)", "Classified State", "State Score"]
        )
        self._table.setMinimumHeight(280)
        self._table.setVisible(False)
        a_lay.addWidget(self._table, 1)
        mid.addWidget(abn_card, 6)

        root.addLayout(mid)

        root.addWidget(
            StatusBanner(
                kind="info",
                title="Educational Use Disclaimer",
                message=EDUCATIONAL_DISCLAIMER,
            )
        )
        root.addStretch(1)

        self.setWidget(content)
        self.on_state_changed()

    def _set_chart_mode(self, mode: str) -> None:
        self._chart_mode = mode
        self._render_chart()

    def on_state_changed(self) -> None:
        result = self.app.state_store.analysis_result
        names = (
            list(result.state_names)
            if result is not None and len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        for idx in range(3):
            self._kpis[f"state_{idx}"].title_label.setText(names[idx].upper())

        if result is None or result.optimal_path is None:
            self._kpis["total"].set_data("Awaiting data", subtitle="Analyzed DP windows")
            for idx in range(3):
                self._kpis[f"state_{idx}"].set_data(
                    "Awaiting data", subtitle=f"DP State {idx}", value_color=TEXT_MUTED
                )
            self._kpis["avg_hr"].set_data("Awaiting data", subtitle="BPM")
            self._canvas.setVisible(False)
            self._chart_empty.setVisible(True)
            self._table.setVisible(False)
            self._abn_empty.setVisible(True)
            self._abn_pill.setText("0 windows")
            return

        counts = compute_state_counts(result.optimal_path, names)
        total = sum(counts.values())
        self._kpis["total"].set_data(f"{total:,}", subtitle=result.display_source)
        for idx, name in enumerate(names):
            c = counts.get(name, 0)
            pct = (c / total * 100.0) if total > 0 else 0.0
            self._kpis[f"state_{idx}"].set_data(
                f"{c:,}", subtitle=f"{pct:.1f}% of windows", value_color=get_state_color(idx)
            )
        if result.avg_hr_bpm is not None:
            self._kpis["avg_hr"].set_data(f"{result.avg_hr_bpm:.1f}", subtitle="BPM")
        else:
            self._kpis["avg_hr"].set_data("N/A", subtitle="Not returned", value_color=TEXT_MUTED)

        self._render_chart()
        self._populate_abnormal_table()

    def _render_chart(self) -> None:
        result = self.app.state_store.analysis_result
        if result is None or result.optimal_path is None or self._fig is None:
            self._canvas.setVisible(False)
            self._chart_empty.setVisible(True)
            return

        self._chart_empty.setVisible(False)
        self._canvas.setVisible(True)

        names = (
            list(result.state_names)
            if len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        counts = compute_state_counts(result.optimal_path, names)
        values = [counts.get(n, 0) for n in names]
        colors = [get_state_color(0), get_state_color(1), get_state_color(2)]
        total = sum(values)

        ax = self._ax
        ax.clear()

        if total == 0:
            apply_mpl_dark_theme(self._fig, ax, grid=False)
            ax.text(
                0.5, 0.5, "No valid classified windows to chart.",
                transform=ax.transAxes, ha="center", va="center", color=TEXT_SECONDARY, fontsize=10,
            )
        elif self._chart_mode == "bar":
            bars = ax.bar(names, values, color=colors, edgecolor="#0B132B", linewidth=0.8, width=0.58)
            max_v = max(values) if values else 1
            ax.set_ylim(0, max_v * 1.24 if max_v > 0 else 1)
            for bar, v in zip(bars, values):
                pct = (v / total * 100.0) if total > 0 else 0.0
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + max_v * 0.03,
                    f"{v:,}\n({pct:.1f}%)",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEXT_PRIMARY,
                )
            apply_mpl_dark_theme(
                self._fig, ax, title="Window Count by DP State", xlabel="DP State", ylabel="Window Count", grid=True
            )
        else:
            nz = [(n, v, c) for n, v, c in zip(names, values, colors) if v > 0]
            ax.set_facecolor(BG_CARD)
            _, _, autotexts = ax.pie(
                [x[1] for x in nz],
                labels=[x[0] for x in nz],
                colors=[x[2] for x in nz],
                autopct="%1.1f%%",
                startangle=90,
                pctdistance=0.77,
                wedgeprops=dict(width=0.42, edgecolor=BG_CARD, linewidth=2),
                textprops=dict(color=TEXT_PRIMARY, fontsize=8.5),
            )
            for t in autotexts:
                t.set_color("#0B132B")
                t.set_fontweight("bold")
                t.set_fontsize(8)
            ax.text(
                0, 0, f"{total:,}\nwindows", ha="center", va="center",
                color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold",
            )
            ax.set_title("DP State Proportion", fontsize=11, fontweight="bold", color=TEXT_PRIMARY, pad=8)

        self._fig.tight_layout(pad=1.2)
        self._canvas.draw_idle()

    def _populate_abnormal_table(self) -> None:
        self._table.setRowCount(0)
        result = self.app.state_store.analysis_result
        if result is None or result.optimal_path is None:
            self._table.setVisible(False)
            self._abn_empty.setVisible(True)
            return

        self._abn_empty.setVisible(False)
        self._table.setVisible(True)

        names = (
            list(result.state_names)
            if len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        rows: List[Tuple[str, str, str, str, int]] = []
        if result.dp_table is not None and not result.dp_table.empty:
            for row in result.dp_table.itertuples(index=False):
                if getattr(row, "is_na", False) is True:
                    continue
                sel = getattr(row, "selected_state", None)
                if sel is None or pd.isna(sel):
                    continue
                try:
                    st_id = int(sel)
                except (TypeError, ValueError):
                    continue
                if st_id == 0:
                    continue
                wi = getattr(row, "window_index", None)
                ws = str(int(wi)) if wi is not None and not pd.isna(wi) else "—"
                s0 = getattr(row, "start_sample", None)
                e0 = getattr(row, "end_sample", None)
                rng = (
                    f"{int(s0)} – {int(e0)}"
                    if (s0 is not None and e0 is not None and not pd.isna(s0) and not pd.isna(e0))
                    else "—"
                )
                st_name = names[st_id] if 0 <= st_id < 3 else f"State {st_id}"
                sc = getattr(row, f"score_{st_id}", None)
                sc_s = f"{float(sc):.4f}" if sc is not None and not pd.isna(sc) else "—"
                rows.append((ws, rng, st_name, sc_s, st_id))
        else:
            for idx, st_id in enumerate(result.optimal_path):
                if st_id == 0:
                    continue
                rows.append((str(idx), "—", names[st_id] if 0 <= st_id < 3 else f"State {st_id}", "—", st_id))

        if not rows:
            self._table.setRowCount(1)
            for c, txt in enumerate(("—", "—", "No abnormal windows", "—")):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setForeground(QBrush(QColor("#5EEAD4")))
                self._table.setItem(0, c, it)
            self._abn_pill.setText("0 windows")
            return

        self._table.setRowCount(len(rows))
        for r_idx, (ws, rng, st_name, sc_s, st_id) in enumerate(rows):
            fg = QBrush(QColor(get_state_color(st_id)))
            bg = QBrush(QColor(get_state_soft_bg(st_id)))
            for c_idx, txt in enumerate((ws, rng, st_name, sc_s)):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    if c_idx == 3
                    else Qt.AlignmentFlag.AlignCenter
                )
                it.setForeground(fg)
                it.setBackground(bg)
                self._table.setItem(r_idx, c_idx, it)
        self._table.resizeColumnsToContents()
        self._abn_pill.setText(f"{len(rows):,} window(s)")

    def cleanup(self) -> None:
        if self._fig is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self._fig)
            except Exception:
                pass
            self._fig = None