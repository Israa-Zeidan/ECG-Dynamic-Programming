"""Optimal Path Backtracking step-through page (PySide6 / QtAgg).

Renders a dark-themed Matplotlib timeline of the 3-state Viterbi optimal path,
highlighting the active window and tracing a dashed arrow backward to its
selected predecessor. Compatible with Python 3.9.6+.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import DEFAULT_STATE_NAMES
from gui.theme import (
    BG_CARD,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    PillBadge,
    apply_mpl_dark_theme,
    get_state_color,
    make_button,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp

_VIEWPORT_WINDOWS = 16


class BacktrackingPage(QScrollArea):
    """Interactive backward step-through visualizer for Viterbi optimal path."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._active_pos: int = 0
        self._path: List[int] = []
        self._preds: List[Optional[int]] = []
        self._state_names: List[str] = list(DEFAULT_STATE_NAMES)
        self._window_indices: List[int] = []

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        # Controls card
        ctrl_card = make_card()
        c_lay = QHBoxLayout(ctrl_card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(8)

        self._btn_reset = make_button("⟲ Reset (End)", on_click=self._jump_to_end)
        self._btn_prev = make_button("← Previous Step", primary=True, on_click=self._step_backward)
        self._btn_next = make_button("Next Step →", on_click=self._step_forward)
        self._btn_start = make_button("Jump to Window 0", on_click=self._jump_to_start)

        c_lay.addWidget(self._btn_reset)
        c_lay.addWidget(self._btn_prev)
        c_lay.addWidget(self._btn_next)
        c_lay.addWidget(self._btn_start)
        c_lay.addStretch(1)

        self._step_pill = PillBadge("Awaiting data", font_size=10)
        c_lay.addWidget(self._step_pill)
        root.addWidget(ctrl_card)

        # Timeline plot card
        plot_card = make_card()
        p_lay = QVBoxLayout(plot_card)
        p_lay.setContentsMargins(14, 12, 14, 12)
        p_lay.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(make_label("Viterbi Predecessor Timeline", size=13, bold=True))
        head.addStretch(1)
        self._viewport_lbl = make_label(
            "Dashed arrow traces the chosen predecessor link backward in time",
            color=TEXT_MUTED,
            size=10,
        )
        head.addWidget(self._viewport_lbl)
        p_lay.addLayout(head)

        self._fig: Optional[Figure] = Figure(figsize=(8.6, 3.2), dpi=100, facecolor=BG_CARD)
        self._ax = self._fig.add_subplot(111)
        apply_mpl_dark_theme(self._fig, self._ax, grid=False)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas.setMinimumHeight(290)
        p_lay.addWidget(self._canvas)

        self._empty_state = EmptyStateWidget(
            title="Awaiting Optimal Path & Predecessors",
            message=(
                "No backtracking sequence is loaded yet. Run analysis once Member 2 "
                "provides optimal_path and predecessors arrays."
            ),
            glyph="⟲",
            sub=True,
            min_height=260,
        )
        p_lay.addWidget(self._empty_state)
        root.addWidget(plot_card)

        # Bottom detail & full sequence row
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        detail_card = make_card()
        d_lay = QVBoxLayout(detail_card)
        d_lay.setContentsMargins(16, 14, 16, 16)
        d_lay.setSpacing(8)
        d_lay.addWidget(make_label("Active Step Detail", size=13, bold=True))

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        self._detail_labels: Dict[str, QLabel] = {}
        fields = (
            ("window", "Window Index"),
            ("chosen", "Chosen State"),
            ("pred", "Predecessor State"),
            ("transition", "Transition Note"),
            ("scores", "Window DP Scores"),
        )
        for r_idx, (key, title) in enumerate(fields):
            grid.addWidget(
                make_label(f"{title}:", color=TEXT_SECONDARY, size=10, bold=True), r_idx, 0
            )
            val_lbl = make_label("—", color=TEXT_MUTED, size=10, mono=(key == "scores"), wrap=True)
            grid.addWidget(val_lbl, r_idx, 1)
            self._detail_labels[key] = val_lbl
        grid.setColumnStretch(1, 1)
        d_lay.addLayout(grid)
        d_lay.addStretch(1)
        bottom.addWidget(detail_card, 2)

        seq_card = make_card()
        s_lay = QVBoxLayout(seq_card)
        s_lay.setContentsMargins(16, 14, 16, 16)
        s_lay.setSpacing(8)
        s_lay.addWidget(
            make_label("Recovered Optimal Sequence (Window → State ID)", size=13, bold=True)
        )
        self._seq_box = QPlainTextEdit()
        self._seq_box.setReadOnly(True)
        self._seq_box.setMinimumHeight(150)
        self._seq_box.setPlainText("Awaiting optimal DP path...")
        s_lay.addWidget(self._seq_box)
        bottom.addWidget(seq_card, 3)

        root.addLayout(bottom)
        root.addStretch(1)

        self.setWidget(content)
        self.on_state_changed()

    def on_state_changed(self) -> None:
        result = self.app.state_store.analysis_result
        if result is None or result.optimal_path is None or len(result.optimal_path) == 0:
            self._path = []
            self._preds = []
            self._window_indices = []
            self._active_pos = 0
            self._set_controls_enabled(False)
            self._canvas.setVisible(False)
            self._empty_state.setVisible(True)
            self._step_pill.setText("Awaiting data")
            for lbl in self._detail_labels.values():
                lbl.setText("—")
                lbl.setStyleSheet(f"color: {TEXT_MUTED}; background: transparent; border: none;")
            self._seq_box.setPlainText("Awaiting optimal DP path...")
            return

        self._state_names = (
            list(result.state_names)
            if len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        self._path = [int(s) for s in result.optimal_path]
        n = len(self._path)

        if result.predecessors is not None and len(result.predecessors) == n:
            self._preds = [
                None if (p is None or (isinstance(p, float) and pd.isna(p))) else int(p)
                for p in result.predecessors
            ]
        elif (
            result.dp_table is not None
            and "predecessor" in result.dp_table.columns
            and len(result.dp_table) == n
        ):
            self._preds = [
                None if pd.isna(v) else int(v) for v in result.dp_table["predecessor"].tolist()
            ]
        else:
            self._preds = [None] + [self._path[i - 1] for i in range(1, n)]

        if (
            result.dp_table is not None
            and "window_index" in result.dp_table.columns
            and len(result.dp_table) == n
        ):
            self._window_indices = [
                int(v) if not pd.isna(v) else i
                for i, v in enumerate(result.dp_table["window_index"].tolist())
            ]
        else:
            self._window_indices = list(range(n))

        self._active_pos = n - 1
        self._set_controls_enabled(True)
        self._empty_state.setVisible(False)
        self._canvas.setVisible(True)

        self._seq_box.setPlainText(
            "  →  ".join(f"W{w}:{self._path[i]}" for i, w in enumerate(self._window_indices))
        )
        self._render_step()

    def _set_controls_enabled(self, enabled: bool) -> None:
        self._btn_reset.setEnabled(enabled)
        self._btn_prev.setEnabled(enabled)
        self._btn_next.setEnabled(enabled)
        self._btn_start.setEnabled(enabled)

    def _jump_to_end(self) -> None:
        if self._path:
            self._active_pos = len(self._path) - 1
            self._render_step()

    def _jump_to_start(self) -> None:
        if self._path:
            self._active_pos = 0
            self._render_step()

    def _step_backward(self) -> None:
        if self._path and self._active_pos > 0:
            self._active_pos -= 1
            self._render_step()

    def _step_forward(self) -> None:
        if self._path and self._active_pos < len(self._path) - 1:
            self._active_pos += 1
            self._render_step()

    def _render_step(self) -> None:
        if not self._path or self._fig is None:
            return
        n = len(self._path)
        pos = max(0, min(self._active_pos, n - 1))
        win_idx = self._window_indices[pos]
        curr_state = self._path[pos]
        pred_state = self._preds[pos]

        back_step = n - pos
        curr_name = self._state_names[curr_state] if 0 <= curr_state < 3 else f"State {curr_state}"
        pred_name = (
            self._state_names[pred_state]
            if pred_state is not None and 0 <= pred_state < 3
            else ("Start" if pos == 0 else "N/A")
        )
        self._step_pill.setText(
            f"Step {back_step} of {n}  |  Window {win_idx}  |  {pred_name} → {curr_name}"
        )

        result = self.app.state_store.analysis_result
        lam = (
            result.params.get("switch_penalty", 2.0)
            if result is not None
            else self.app.state_store.dp_params.get("switch_penalty", 2.0)
        )

        self._detail_labels["window"].setText(f"Window {win_idx} (position {pos + 1} of {n})")
        self._detail_labels["window"].setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")
        self._detail_labels["chosen"].setText(f"State {curr_state} — {curr_name}")
        self._detail_labels["chosen"].setStyleSheet(
            f"color: {get_state_color(curr_state)}; font-weight: 700; background: transparent; border: none;"
        )

        if pred_state is None:
            self._detail_labels["pred"].setText("None (initial window)" if pos == 0 else "Unavailable")
            self._detail_labels["pred"].setStyleSheet(f"color: {TEXT_SECONDARY}; background: transparent; border: none;")
            self._detail_labels["transition"].setText("Base case — backtracking stops here.")
            self._detail_labels["transition"].setStyleSheet(f"color: {TEXT_SECONDARY}; background: transparent; border: none;")
        else:
            prev_win = self._window_indices[pos - 1] if pos > 0 else win_idx - 1
            self._detail_labels["pred"].setText(f"Window {prev_win}: State {pred_state} — {pred_name}")
            self._detail_labels["pred"].setStyleSheet(
                f"color: {get_state_color(pred_state)}; background: transparent; border: none;"
            )
            if pred_state == curr_state:
                self._detail_labels["transition"].setText("Self-transition (no switch penalty applied).")
                self._detail_labels["transition"].setStyleSheet("color: #5EEAD4; background: transparent; border: none;")
            else:
                self._detail_labels["transition"].setText(
                    f"State switch ({pred_state} → {curr_state}); λ = {lam} penalty considered."
                )
                self._detail_labels["transition"].setStyleSheet("color: #FCD34D; background: transparent; border: none;")

        score_text = "Not provided"
        if result is not None and result.dp_table is not None and pos < len(result.dp_table):
            row = result.dp_table.iloc[pos]
            parts = []
            for s_i in range(3):
                col = f"score_{s_i}"
                if col in result.dp_table.columns and not pd.isna(row[col]):
                    parts.append(f"S{s_i}={float(row[col]):.3f}")
                else:
                    parts.append(f"S{s_i}=—")
            score_text = "  |  ".join(parts)
        self._detail_labels["scores"].setText(score_text)
        self._detail_labels["scores"].setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent; border: none;")

        self._btn_prev.setEnabled(pos > 0)
        self._btn_next.setEnabled(pos < n - 1)

        half = _VIEWPORT_WINDOWS // 2
        start_i = max(0, pos - half)
        end_i = min(n, start_i + _VIEWPORT_WINDOWS)
        start_i = max(0, end_i - _VIEWPORT_WINDOWS)
        xs = list(range(start_i, end_i))
        ys = [self._path[i] for i in xs]

        ax = self._ax
        ax.clear()
        ax.plot(xs, ys, color="#334155", linewidth=2.0, zorder=1, alpha=0.8)

        for i, y in zip(xs, ys):
            is_curr = i == pos
            is_pred = i == pos - 1 and pred_state is not None
            color = get_state_color(y)
            size = 240 if is_curr else (160 if is_pred else 105)
            edge = "#F1F5F9" if is_curr else ("#FCD34D" if is_pred else "#0B132B")
            lw = 2.2 if is_curr else (1.8 if is_pred else 0.8)
            ax.scatter([i], [y], s=size, color=color, edgecolors=edge, linewidths=lw, zorder=3)
            ax.text(
                i,
                y + (0.28 if y < 2 else -0.34),
                f"W{self._window_indices[i]}",
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold" if is_curr else "normal",
                color=TEXT_PRIMARY if is_curr else TEXT_SECONDARY,
            )

        if pos > 0 and pred_state is not None and (pos - 1) >= start_i:
            ax.annotate(
                "",
                xy=(pos - 1, pred_state),
                xytext=(pos, curr_state),
                arrowprops=dict(
                    arrowstyle="->,head_width=0.35,head_length=0.5",
                    linestyle="--",
                    linewidth=2.0,
                    color="#FCD34D",
                    shrinkA=11,
                    shrinkB=11,
                    connectionstyle="arc3,rad=0.18",
                ),
                zorder=4,
            )

        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(self._state_names, color=TEXT_PRIMARY, fontsize=9)
        ax.set_ylim(-0.65, 2.65)
        ax.set_xlim(start_i - 0.65, end_i - 0.35)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(self._window_indices[i]) for i in xs], fontsize=8)

        apply_mpl_dark_theme(
            self._fig,
            ax,
            title=f"Optimal Path Backtracking — Windows {self._window_indices[start_i]}–{self._window_indices[end_i - 1]}",
            xlabel="Window Index",
            ylabel="Selected DP State",
            grid=True,
        )
        self._viewport_lbl.setText(f"Viewing {end_i - start_i} of {n} windows (centered on W{win_idx})")
        self._fig.tight_layout(pad=1.3)
        self._canvas.draw_idle()

    def cleanup(self) -> None:
        if self._fig is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self._fig)
            except Exception:
                pass
            self._fig = None