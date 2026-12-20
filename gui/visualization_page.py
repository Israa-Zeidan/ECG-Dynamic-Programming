"""Interactive ECG Signal Visualization page using Matplotlib QtAgg (PySide6).

Embeds ``FigureCanvasQTAgg`` + ``NavigationToolbar2QT`` (no Tk anywhere) with
toggleable layers for Original ECG, Filtered ECG, Detected R-Peaks, optional
XQRS overlay, and abnormal 3-state DP windows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Set

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from gui.theme import (
    BG_CARD,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    PillBadge,
    apply_mpl_dark_theme,
    make_card,
    make_label,
    style_mpl_legend,
    style_mpl_qt_toolbar,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp

_RAW_SIGNAL_COLOR = "#60A5FA"
_FILTERED_SIGNAL_COLOR = "#2DD4BF"
_RPEAK_COLOR = "#F87171"
_XQRS_COLOR = "#FBBF24"


class VisualizationPage(QWidget):
    """Dark-themed interactive ECG waveform viewer (QtAgg)."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        # Layer toggle bar
        ctrl_card = make_card()
        c_lay = QHBoxLayout(ctrl_card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(14)

        self._cb_raw = QCheckBox("Original ECG")
        self._cb_raw.setChecked(True)
        self._cb_flt = QCheckBox("Filtered ECG")
        self._cb_flt.setChecked(True)
        self._cb_rpeaks = QCheckBox("Detected R-Peaks")
        self._cb_rpeaks.setChecked(True)
        self._cb_xqrs = QCheckBox("XQRS Overlay")
        self._cb_xqrs.setChecked(False)
        self._cb_windows = QCheckBox("Abnormal DP Windows")
        self._cb_windows.setChecked(True)

        for cb in (self._cb_raw, self._cb_flt, self._cb_rpeaks, self._cb_xqrs, self._cb_windows):
            cb.toggled.connect(self._redraw_plot)
            c_lay.addWidget(cb)

        c_lay.addStretch(1)
        self._info_pill = PillBadge("Awaiting data", font_size=10)
        c_lay.addWidget(self._info_pill)
        root.addWidget(ctrl_card)

        # Main plot card
        plot_card = make_card()
        p_lay = QVBoxLayout(plot_card)
        p_lay.setContentsMargins(12, 12, 12, 12)
        p_lay.setSpacing(8)

        self._fig: Optional[Figure] = Figure(figsize=(8.6, 4.6), dpi=100, facecolor=BG_CARD)
        self._ax = self._fig.add_subplot(111)
        apply_mpl_dark_theme(
            self._fig,
            self._ax,
            title="ECG Waveform",
            xlabel="Time (s) / Sample Index",
            ylabel="Amplitude (mV / a.u.)",
        )
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        style_mpl_qt_toolbar(self._toolbar)

        p_lay.addWidget(self._toolbar)
        p_lay.addWidget(self._canvas, 1)

        self._empty_state = EmptyStateWidget(
            title="Awaiting ECG Signal Data",
            message=(
                "No raw or filtered ECG waveform has been returned by the backend yet. "
                "Load an input on 'Upload ECG' and run analysis once Members 1 & 2 are connected."
            ),
            glyph="∿",
            sub=True,
            min_height=320,
        )
        p_lay.addWidget(self._empty_state, 1)

        footer = make_card(sub=True)
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(12, 8, 12, 8)
        self._footer_lbl = make_label(
            "Signal: Awaiting data   |   Sampling Rate: —   |   R-Peaks: —   |   XQRS: —",
            color=TEXT_MUTED,
            size=10,
            mono=True,
        )
        f_lay.addWidget(self._footer_lbl)
        p_lay.addWidget(footer)

        root.addWidget(plot_card, 1)
        self.on_state_changed()

    def on_state_changed(self) -> None:
        result = self.app.state_store.analysis_result
        has_xqrs = (
            result is not None
            and result.xqrs_peaks is not None
            and len(result.xqrs_peaks) > 0
        )
        self._cb_xqrs.setEnabled(has_xqrs)
        self._cb_xqrs.setText("XQRS Overlay" if has_xqrs else "XQRS Overlay (N/A)")
        self._redraw_plot()

    def _redraw_plot(self) -> None:
        if self._fig is None:
            return
        result = self.app.state_store.analysis_result
        raw = result.raw_signal if result is not None else None
        filtered = result.filtered_signal if result is not None else None
        has_raw = raw is not None and len(raw) > 0
        has_filtered = filtered is not None and len(filtered) > 0

        if result is None or (not has_raw and not has_filtered):
            self._toolbar.setVisible(False)
            self._canvas.setVisible(False)
            self._empty_state.setVisible(True)
            if result is not None:
                self._info_pill.setText("No waveform in result")
                self._footer_lbl.setText(
                    f"Source: {result.display_source}   |   "
                    "No time-series ECG waveform arrays were returned by the backend."
                )
            else:
                self._info_pill.setText("Awaiting data")
                self._footer_lbl.setText(
                    "Signal: Awaiting data   |   Sampling Rate: —   |   R-Peaks: —   |   XQRS: —"
                )
            return

        self._empty_state.setVisible(False)
        self._toolbar.setVisible(True)
        self._canvas.setVisible(True)

        ax = self._ax
        ax.clear()

        fs = (
            float(result.sampling_rate)
            if result.sampling_rate is not None and result.sampling_rate > 0
            else None
        )
        use_time = fs is not None
        x_label = "Time (seconds)" if use_time else "Sample Index"

        def _to_x(val: Any) -> np.ndarray:
            arr = np.arange(val, dtype=float) if isinstance(val, int) else np.asarray(val, dtype=float)
            return (arr / fs) if (use_time and fs is not None) else arr

        ref_signal = filtered if has_filtered else raw
        assert ref_signal is not None
        n_samples = len(ref_signal)
        legend_handles: List[Any] = []

        if self._cb_windows.isChecked() and result.dp_table is not None and not result.dp_table.empty:
            from gui.theme import get_state_color

            seen_states: Set[int] = set()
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
                s0 = getattr(row, "start_sample", None)
                e0 = getattr(row, "end_sample", None)
                if s0 is None or e0 is None or pd.isna(s0) or pd.isna(e0):
                    continue
                x0 = float(s0) / fs if (use_time and fs is not None) else float(s0)
                x1 = float(e0) / fs if (use_time and fs is not None) else float(e0)
                color = get_state_color(st_id)
                ax.axvspan(x0, x1, color=color, alpha=0.16, linewidth=0, zorder=1)
                seen_states.add(st_id)

            for st_id in sorted(seen_states):
                name = result.state_names[st_id] if 0 <= st_id < len(result.state_names) else f"State {st_id}"
                c = get_state_color(st_id)
                legend_handles.append(Patch(facecolor=c, alpha=0.35, edgecolor=c, label=f"DP: {name}"))

        if self._cb_raw.isChecked() and has_raw and raw is not None:
            (l_raw,) = ax.plot(
                _to_x(len(raw)), raw, color=_RAW_SIGNAL_COLOR, linewidth=1.0, alpha=0.65, label="Original ECG", zorder=2
            )
            legend_handles.append(l_raw)

        if self._cb_flt.isChecked() and has_filtered and filtered is not None:
            (l_flt,) = ax.plot(
                _to_x(len(filtered)), filtered, color=_FILTERED_SIGNAL_COLOR, linewidth=1.25, alpha=0.95, label="Filtered ECG", zorder=3
            )
            legend_handles.append(l_flt)

        if self._cb_rpeaks.isChecked() and result.r_peaks is not None and len(result.r_peaks) > 0:
            peaks = np.asarray(result.r_peaks, dtype=int)
            valid = peaks[(peaks >= 0) & (peaks < n_samples)]
            if len(valid) > 0:
                sc_r = ax.scatter(
                    _to_x(valid),
                    np.asarray(ref_signal)[valid],
                    color=_RPEAK_COLOR,
                    s=34,
                    marker="o",
                    edgecolors="#0B132B",
                    linewidths=0.6,
                    label=f"R-Peaks ({len(valid)})",
                    zorder=4,
                )
                legend_handles.append(sc_r)

        if self._cb_xqrs.isChecked() and result.xqrs_peaks is not None and len(result.xqrs_peaks) > 0:
            xp = np.asarray(result.xqrs_peaks, dtype=int)
            valid_x = xp[(xp >= 0) & (xp < n_samples)]
            if len(valid_x) > 0:
                sc_x = ax.scatter(
                    _to_x(valid_x),
                    np.asarray(ref_signal)[valid_x],
                    color=_XQRS_COLOR,
                    s=46,
                    marker="^",
                    alpha=0.9,
                    label=f"XQRS ({len(valid_x)})",
                    zorder=5,
                )
                legend_handles.append(sc_x)

        apply_mpl_dark_theme(
            self._fig,
            ax,
            title=f"ECG Waveform — {result.display_source}",
            xlabel=x_label,
            ylabel="Amplitude (mV / a.u.)",
            grid=True,
        )
        if legend_handles:
            leg = ax.legend(handles=legend_handles, loc="upper right", ncol=min(4, len(legend_handles)))
            style_mpl_legend(leg)
        else:
            ax.text(
                0.5,
                0.5,
                "All waveform overlays are hidden. Enable a layer above.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=TEXT_SECONDARY,
                fontsize=11,
            )

        self._fig.tight_layout(pad=1.4)
        self._canvas.draw_idle()

        fs_txt = f"{fs:.1f} Hz" if fs is not None else "Unknown"
        dur_txt = f" ({n_samples / fs:.1f}s)" if fs is not None else ""
        r_txt = f"{len(result.r_peaks):,}" if result.r_peaks is not None else "—"
        xq_txt = f"{len(result.xqrs_peaks):,}" if result.xqrs_peaks is not None else "—"
        self._info_pill.setText(f"{n_samples:,} samples{dur_txt}")
        self._footer_lbl.setText(
            f"Source: {result.display_source}   |   Sampling Rate: {fs_txt}   |   "
            f"R-Peaks: {r_txt}   |   XQRS: {xq_txt}"
        )

    def cleanup(self) -> None:
        if self._fig is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self._fig)
            except Exception:
                pass
            self._fig = None