"""Overview Dashboard page for CardioInsight (PySide6).

Displays a responsive 3x2 grid of KPI cards, a 4-stage pipeline workflow strip,
a live Member 1 & 2 backend module checklist, and quick navigation actions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import (
    DEFAULT_STATE_NAMES,
    EXPECTED_BACKEND_MODULES,
    SRC_DIR,
    compute_state_counts,
    get_backend_status_message,
    get_missing_backend_modules,
    is_backend_available,
)
from gui.theme import (
    ACCENT,
    ACCENT_SOFT_BG,
    BG_CARD_ALT,
    BG_INPUT,
    BORDER_SUBTLE,
    STATE_0_COLOR,
    STATE_1_COLOR,
    STATE_2_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    KpiCard,
    PillBadge,
    StatusBanner,
    get_state_color,
    make_button,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp

_WORKFLOW_STEPS: Tuple[Tuple[str, str, str], ...] = (
    ("1", "Load ECG", "CSV or MIT-BIH (M3)"),
    ("2", "Peak Detection", "Filter & R-peaks (M1)"),
    ("3", "Viterbi DP", "3-state scoring (M2)"),
    ("4", "Review & Export", "Plots & PDF/CSV (M3)"),
)


class DashboardPage(QScrollArea):
    """Landing dashboard summarizing active input, DP metrics, and system status."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(18, 18, 18, 18)
        self._layout.setSpacing(14)

        self._kpis: Dict[str, KpiCard] = {}
        self._step_frames: List[QFrame] = []
        self._step_badges: List[QLabel] = []
        self._module_badges: Dict[str, PillBadge] = {}

        self._build_status_banner()
        self._build_kpi_grid()
        self._build_workflow_strip()
        self._build_bottom_row()
        self._layout.addStretch(1)

        self.setWidget(content)
        self.on_state_changed()

    # ------------------------------------------------------------------
    # Layout Builders
    # ------------------------------------------------------------------
    def _build_status_banner(self) -> None:
        self._banner = StatusBanner(
            kind="warning",
            title="Backend Integration Pending",
            message=get_backend_status_message(),
        )
        self._layout.addWidget(self._banner)

    def _build_kpi_grid(self) -> None:
        sec = QLabel("KEY ANALYSIS METRICS")
        sec.setObjectName("SectionLabel")
        self._layout.addWidget(sec)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)

        specs: Tuple[Tuple[str, str, str, str], ...] = (
            ("source", "Source File / Record", "No input selected yet", ACCENT),
            ("r_peaks", "Detected R-Peaks", "Requires M1 peak detection", "#38BDF8"),
            ("avg_hr", "Average Heart Rate", "BPM from detected peaks", "#A78BFA"),
            ("state_0", DEFAULT_STATE_NAMES[0], "DP State 0 windows", STATE_0_COLOR),
            ("state_1", DEFAULT_STATE_NAMES[1], "DP State 1 windows", STATE_1_COLOR),
            ("state_2", DEFAULT_STATE_NAMES[2], "DP State 2 windows", STATE_2_COLOR),
        )
        for idx, (key, title, sub, color) in enumerate(specs):
            r, c = divmod(idx, 3)
            card = KpiCard(title, value="Awaiting data", subtitle=sub, accent_color=color)
            grid.addWidget(card, r, c)
            grid.setColumnStretch(c, 1)
            self._kpis[key] = card

        self._layout.addLayout(grid)

    def _build_workflow_strip(self) -> None:
        card = make_card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(make_label("Analysis Workflow Pipeline", size=13, bold=True))
        head.addStretch(1)
        self._params_lbl = make_label(
            "λ = 2.0   |   σ = 5.0 BPM   |   HR: mean_rr",
            color=TEXT_SECONDARY,
            size=10,
            mono=True,
        )
        head.addWidget(self._params_lbl)
        lay.addLayout(head)

        steps_row = QHBoxLayout()
        steps_row.setSpacing(8)
        for idx, (num, title, sub) in enumerate(_WORKFLOW_STEPS):
            step = make_card(sub=True)
            s_lay = QHBoxLayout(step)
            s_lay.setContentsMargins(10, 10, 10, 10)
            s_lay.setSpacing(10)

            badge = QLabel(num)
            badge.setFixedSize(26, 26)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"background-color: {BG_CARD_ALT}; color: {TEXT_SECONDARY}; "
                f"border-radius: 13px; font-weight: 700; font-size: 11px; border: none;"
            )
            s_lay.addWidget(badge)

            t_col = QVBoxLayout()
            t_col.setSpacing(1)
            t_col.addWidget(make_label(title, size=11, bold=True))
            t_col.addWidget(make_label(sub, color=TEXT_MUTED, size=9))
            s_lay.addLayout(t_col, 1)

            steps_row.addWidget(step, 1)
            self._step_frames.append(step)
            self._step_badges.append(badge)

            if idx < len(_WORKFLOW_STEPS) - 1:
                steps_row.addWidget(
                    make_label("→", color=TEXT_MUTED, size=14, bold=True)
                )

        lay.addLayout(steps_row)
        self._layout.addWidget(card)

    def _build_bottom_row(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(12)

        # Left: Backend Module Status Checklist
        status_card = make_card()
        s_lay = QVBoxLayout(status_card)
        s_lay.setContentsMargins(16, 14, 16, 16)
        s_lay.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(
            make_label("Member 1 & 2 Backend Modules (proj2/src/)", size=13, bold=True)
        )
        head.addStretch(1)
        head.addWidget(
            make_button("Re-check src/", primary=False, on_click=self._recheck_backend)
        )
        s_lay.addLayout(head)

        self._backend_summary_lbl = make_label("", color=TEXT_SECONDARY, size=10, wrap=True)
        s_lay.addWidget(self._backend_summary_lbl)

        mod_grid = QGridLayout()
        mod_grid.setSpacing(6)
        for idx, mod_name in enumerate(EXPECTED_BACKEND_MODULES):
            r, c = divmod(idx, 3)
            item = make_card(sub=True)
            i_lay = QHBoxLayout(item)
            i_lay.setContentsMargins(8, 6, 8, 6)
            i_lay.setSpacing(6)
            i_lay.addWidget(make_label(mod_name, color=TEXT_PRIMARY, size=9, mono=True), 1)
            badge = PillBadge(
                "Missing",
                fg_color="#2B1F0B",
                border_color="#92400E",
                text_color="#FCD34D",
                font_size=9,
            )
            i_lay.addWidget(badge)
            mod_grid.addWidget(item, r, c)
            mod_grid.setColumnStretch(c, 1)
            self._module_badges[mod_name] = badge

        s_lay.addLayout(mod_grid)
        s_lay.addStretch(1)
        row.addWidget(status_card, 3)

        # Right: Quick Actions
        actions_card = make_card()
        a_lay = QVBoxLayout(actions_card)
        a_lay.setContentsMargins(16, 14, 16, 16)
        a_lay.setSpacing(8)

        a_lay.addWidget(make_label("Quick Actions", size=13, bold=True))
        a_lay.addWidget(
            make_button(
                "Upload CSV or Select MIT-BIH Record",
                primary=True,
                on_click=lambda: self.app.navigate("upload"),
            )
        )
        a_lay.addWidget(
            make_button(
                "Open ECG Signal Viewer",
                on_click=lambda: self.app.navigate("visualization"),
            )
        )
        a_lay.addWidget(
            make_button(
                "Inspect 3-State DP Table",
                on_click=lambda: self.app.navigate("dp_analysis"),
            )
        )
        a_lay.addWidget(
            make_button(
                "Export CSV / PDF Report",
                on_click=lambda: self.app.navigate("export"),
            )
        )
        a_lay.addStretch(1)
        a_lay.addWidget(
            make_label(
                "No mock signals or fabricated counts are displayed. "
                "Metrics remain empty until Members 1 & 2 return real analysis data.",
                color=TEXT_MUTED,
                size=9,
                wrap=True,
            )
        )
        row.addWidget(actions_card, 2)
        self._layout.addLayout(row)

    # ------------------------------------------------------------------
    # Actions & State Sync
    # ------------------------------------------------------------------
    def _recheck_backend(self) -> None:
        self.app.update_state(
            backend_connected=is_backend_available(),
            missing_modules=get_missing_backend_modules(),
        )

    def on_state_changed(self) -> None:
        state = self.app.state_store
        result = state.analysis_result
        params = state.dp_params

        lam = params.get("switch_penalty", 2.0)
        sigma = params.get("sigma_bpm", 5.0)
        hr_src = params.get("hr_source", "mean_rr")
        self._params_lbl.setText(f"λ = {lam}   |   σ = {sigma} BPM   |   HR: {hr_src}")

        if result is not None and not result.error:
            self._banner.set_content(
                "success",
                "Analysis Complete",
                f"Loaded results for {result.display_source} ({result.analysis_date}).",
            )
        elif state.backend_connected:
            self._banner.set_content(
                "info",
                "Backend Files Detected",
                get_backend_status_message(),
            )
        else:
            self._banner.set_content(
                "warning",
                "Backend Integration Pending",
                get_backend_status_message(),
            )

        # Source KPI
        if result is not None:
            self._kpis["source"].set_data(
                result.display_source, subtitle=f"Analyzed {result.analysis_date}"
            )
        elif state.selected_source_value:
            lbl = state.active_source_label
            short = lbl if len(lbl) <= 22 else f"{lbl[:19]}..."
            if state.selected_source_type == "csv" and state.csv_preview:
                sub = (
                    f"{state.csv_preview.get('row_count', 0):,} rows · "
                    f"{state.csv_preview.get('col_count', 0)} columns (ready)"
                )
            else:
                sub = "Selected and awaiting backend run"
            self._kpis["source"].set_data(short, subtitle=sub)
        else:
            self._kpis["source"].set_data(
                "Awaiting data", subtitle="Upload a CSV or select an MIT-BIH record"
            )

        # R-peaks KPI
        if result is not None and result.r_peaks is not None:
            sub = (
                f"XQRS overlay: {len(result.xqrs_peaks):,} peaks"
                if result.xqrs_peaks is not None
                else "Primary detector peaks"
            )
            self._kpis["r_peaks"].set_data(f"{len(result.r_peaks):,}", subtitle=sub)
        else:
            self._kpis["r_peaks"].set_data(
                "Awaiting data", subtitle="Requires M1 peak detection"
            )

        # Avg HR KPI
        if result is not None and result.avg_hr_bpm is not None:
            self._kpis["avg_hr"].set_data(
                f"{result.avg_hr_bpm:.1f} BPM",
                subtitle=f"Source setting: {result.params.get('hr_source', hr_src)}",
            )
        else:
            self._kpis["avg_hr"].set_data(
                "Awaiting data", subtitle="BPM from detected peaks"
            )

        # 3 DP State KPIs
        names = (
            result.state_names
            if result is not None and len(result.state_names) == 3
            else DEFAULT_STATE_NAMES
        )
        counts = (
            result.counts
            if result is not None and result.counts
            else (
                compute_state_counts(result.optimal_path, names)
                if result is not None and result.optimal_path is not None
                else {}
            )
        )
        total = sum(counts.values()) if counts else 0

        for idx in range(3):
            name = names[idx]
            if result is not None and result.optimal_path is not None:
                cnt = counts.get(name, 0)
                pct = (cnt / total * 100.0) if total > 0 else 0.0
                self._kpis[f"state_{idx}"].set_data(
                    f"{cnt:,}",
                    subtitle=f"{pct:.1f}% of {total:,} windows",
                    value_color=get_state_color(idx),
                    title=name,
                )
            else:
                self._kpis[f"state_{idx}"].set_data(
                    "Awaiting data",
                    subtitle=f"DP State {idx} windows",
                    value_color=TEXT_MUTED,
                    title=name,
                )

        # Workflow step states
        has_input = bool(state.selected_source_value)
        has_result = result is not None and not result.error
        has_peaks = has_result and result.r_peaks is not None
        has_dp = has_result and result.optimal_path is not None

        step_states = [
            "done" if (has_input or has_result) else "pending",
            "done" if has_peaks else ("ready" if state.backend_connected and has_input else "pending"),
            "done" if has_dp else ("ready" if state.backend_connected and has_input else "pending"),
            "done" if has_result else "pending",
        ]
        for frame, badge, st in zip(self._step_frames, self._step_badges, step_states):
            if st == "done":
                frame.setStyleSheet(
                    f"QFrame#SubCard {{ background-color: {ACCENT_SOFT_BG}; "
                    f"border: 1px solid #115E59; border-radius: 9px; }}"
                )
                badge.setStyleSheet(
                    f"background-color: {ACCENT}; color: #062020; "
                    f"border-radius: 13px; font-weight: 800; font-size: 11px; border: none;"
                )
            elif st == "ready":
                frame.setStyleSheet(
                    "QFrame#SubCard { background-color: #1B1915; "
                    "border: 1px solid #92400E; border-radius: 9px; }"
                )
                badge.setStyleSheet(
                    "background-color: #92400E; color: #FDE68A; "
                    "border-radius: 13px; font-weight: 700; font-size: 11px; border: none;"
                )
            else:
                frame.setStyleSheet(
                    f"QFrame#SubCard {{ background-color: {BG_INPUT}; "
                    f"border: 1px solid {BORDER_SUBTLE}; border-radius: 9px; }}"
                )
                badge.setStyleSheet(
                    f"background-color: {BG_CARD_ALT}; color: {TEXT_SECONDARY}; "
                    f"border-radius: 13px; font-weight: 700; font-size: 11px; border: none;"
                )

        # Backend module checklist
        missing_set = set(state.missing_modules)
        for mod_name, badge in self._module_badges.items():
            if mod_name not in missing_set and SRC_DIR.is_dir():
                badge.set_style("#0D2B2A", "#115E59", "#5EEAD4", text="Found")
            else:
                badge.set_style("#2B1F0B", "#92400E", "#FCD34D", text="Missing")

        if state.backend_connected:
            self._backend_summary_lbl.setText(
                f"All {len(EXPECTED_BACKEND_MODULES)} expected files detected in {SRC_DIR}."
            )
        else:
            self._backend_summary_lbl.setText(
                f"{len(missing_set)} of {len(EXPECTED_BACKEND_MODULES)} expected backend files "
                f"are missing from {SRC_DIR}. The GUI remains fully usable in standalone mode."
            )