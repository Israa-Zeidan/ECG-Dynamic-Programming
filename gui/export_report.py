"""CSV and ReportLab PDF export utilities plus Export Report page (PySide6).

Uses Matplotlib's non-interactive ``FigureCanvasAgg`` + ``BytesIO`` inside
background daemon threads and marshals UI updates safely via Qt signals
(``app.run_on_ui``). Compatible with Python 3.9.6+.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image as RLImage,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except Exception as exc:
    raise RuntimeError(
        "PDF export requires ReportLab compatible with this Python version "
        f"(Python 3.10+ for current ReportLab releases). Details: {exc}"
    ) from exc

from gui.backend_adapter import AnalysisResult, DEFAULT_STATE_NAMES, compute_state_counts
from gui.theme import (
    EDUCATIONAL_DISCLAIMER,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    EmptyStateWidget,
    StatusBanner,
    get_state_color,
    make_button,
    make_card,
    make_label,
)

if TYPE_CHECKING:
    from gui.app import CardioInsightApp

_MAX_PDF_ABNORMAL_ROWS = 50


# ---------------------------------------------------------------------------
# Pure Export Functions (Independently Testable)
# ---------------------------------------------------------------------------
def _extract_abnormal_rows(result: AnalysisResult) -> List[List[str]]:
    names = (
        list(result.state_names)
        if len(result.state_names) == 3
        else list(DEFAULT_STATE_NAMES)
    )
    rows: List[List[str]] = []
    if result.dp_table is not None and not result.dp_table.empty:
        for rec in result.dp_table.itertuples(index=False):
            if getattr(rec, "is_na", False) is True:
                continue
            sel = getattr(rec, "selected_state", None)
            if sel is None or pd.isna(sel):
                continue
            try:
                st_id = int(sel)
            except (TypeError, ValueError):
                continue
            if st_id == 0:
                continue
            wi = getattr(rec, "window_index", None)
            ws = str(int(wi)) if wi is not None and not pd.isna(wi) else "N/A"
            s0 = getattr(rec, "start_sample", None)
            e0 = getattr(rec, "end_sample", None)
            rng = (
                f"{int(s0)} - {int(e0)}"
                if (s0 is not None and e0 is not None and not pd.isna(s0) and not pd.isna(e0))
                else "N/A"
            )
            st_name = names[st_id] if 0 <= st_id < 3 else f"State {st_id}"
            sc = getattr(rec, f"score_{st_id}", None)
            sc_s = f"{float(sc):.4f}" if sc is not None and not pd.isna(sc) else "N/A"
            rows.append([ws, rng, st_name, sc_s])
    elif result.optimal_path is not None:
        for idx, st_id in enumerate(result.optimal_path):
            if st_id == 0:
                continue
            rows.append([str(idx), "N/A", names[st_id] if 0 <= st_id < 3 else f"State {st_id}", "N/A"])
    return rows


def _render_summary_chart_png(result: AnalysisResult, chart_mode: str = "bar") -> io.BytesIO:
    names = (
        list(result.state_names)
        if len(result.state_names) == 3
        else list(DEFAULT_STATE_NAMES)
    )
    counts = compute_state_counts(result.optimal_path, names)
    values = [counts.get(n, 0) for n in names]
    palette = [get_state_color(0), get_state_color(1), get_state_color(2)]
    total = sum(values)

    fig = Figure(figsize=(5.6, 2.8), dpi=160, facecolor="#FFFFFF")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#F8FAFC")

    if total == 0:
        ax.axis("off")
        ax.text(
            0.5, 0.5, "No valid classified windows available.",
            ha="center", va="center", fontsize=10, color="#475569",
        )
    elif chart_mode.lower().startswith("donut"):
        nz = [(n, v, c) for n, v, c in zip(names, values, palette) if v > 0]
        ax.set_facecolor("#FFFFFF")
        _, _, autotexts = ax.pie(
            [x[1] for x in nz],
            labels=[x[0] for x in nz],
            colors=[x[2] for x in nz],
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.77,
            wedgeprops=dict(width=0.42, edgecolor="#FFFFFF", linewidth=2),
            textprops=dict(color="#0F172A", fontsize=9),
        )
        for txt in autotexts:
            txt.set_color("#0F172A")
            txt.set_fontweight("bold")
            txt.set_fontsize(8)
        ax.text(0, 0, f"{total:,}\nwindows", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.set_title("DP State Distribution (Donut)", fontsize=10.5, fontweight="bold", color="#0F172A")
    else:
        bars = ax.bar(names, values, color=palette, edgecolor="#0F172A", linewidth=0.6, width=0.55)
        max_v = max(values) if values else 1
        ax.set_ylim(0, max_v * 1.25 if max_v > 0 else 1)
        for bar, v in zip(bars, values):
            pct = (v / total * 100.0) if total > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max_v * 0.03,
                f"{v:,} ({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A",
            )
        ax.grid(axis="y", color="#CBD5E1", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748B")
        ax.spines["bottom"].set_color("#64748B")
        ax.tick_params(colors="#334155", labelsize=8.5)
        ax.set_ylabel("Window Count", fontsize=9, color="#334155")
        ax.set_title("DP State Distribution (Bar)", fontsize=10.5, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    return buf


def export_results_csv(result: AnalysisResult, output_path: Union[str, Path]) -> Path:
    """Write metadata header, DP parameters, counts, disclaimer, and window table to CSV."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    names = (
        list(result.state_names)
        if len(result.state_names) == 3
        else list(DEFAULT_STATE_NAMES)
    )
    counts = compute_state_counts(result.optimal_path, names)
    p = result.params or {}

    with dest.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# CardioInsight — ECG & 3-State Viterbi DP Report\n")
        handle.write(f"# Source: {result.display_source}\n")
        handle.write(f"# Record ID: {result.record_id or 'N/A'}\n")
        handle.write(f"# Source File: {result.source_file or 'N/A'}\n")
        handle.write(f"# Run Date: {result.analysis_date}\n")
        handle.write(
            f"# Parameters: switch_penalty={p.get('switch_penalty', 'N/A')}, "
            f"sigma_bpm={p.get('sigma_bpm', 'N/A')}, hr_source={p.get('hr_source', 'N/A')}\n"
        )
        handle.write(f"# Sampling Rate (Hz): {result.sampling_rate if result.sampling_rate is not None else 'N/A'}\n")
        handle.write(f"# Average HR (BPM): {f'{result.avg_hr_bpm:.2f}' if result.avg_hr_bpm is not None else 'N/A'}\n")
        handle.write("# State Counts: " + ", ".join(f"{n}={counts.get(n, 0)}" for n in names) + "\n")
        handle.write(f"# Disclaimer: {EDUCATIONAL_DISCLAIMER}\n")

        writer = csv.writer(handle)
        if result.dp_table is not None and not result.dp_table.empty:
            cols = list(result.dp_table.columns)
            add_name = "selected_state_name" not in cols
            if add_name:
                cols.append("selected_state_name")
            writer.writerow(cols)
            for row in result.dp_table.itertuples(index=False, name=None):
                row_out = ["" if pd.isna(v) else v for v in row]
                if add_name:
                    row_dict = dict(zip(result.dp_table.columns, row))
                    sel = row_dict.get("selected_state")
                    if sel is None or pd.isna(sel):
                        lbl = "N/A"
                    else:
                        try:
                            sid = int(sel)
                            lbl = names[sid] if 0 <= sid < 3 else str(sid)
                        except (TypeError, ValueError):
                            lbl = str(sel)
                    row_out.append(lbl)
                writer.writerow(row_out)
        else:
            writer.writerow(["window_index", "selected_state", "selected_state_name"])
            for idx, st_id in enumerate(result.optimal_path or []):
                writer.writerow([idx, st_id, names[st_id] if 0 <= st_id < 3 else str(st_id)])
    return dest


def export_results_pdf(
    result: AnalysisResult,
    output_path: Union[str, Path],
    chart_mode: str = "bar",
) -> Path:
    """Generate a formatted ReportLab PDF report with an embedded Matplotlib chart."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    names = (
        list(result.state_names)
        if len(result.state_names) == 3
        else list(DEFAULT_STATE_NAMES)
    )
    counts = compute_state_counts(result.optimal_path, names)
    total = sum(counts.values())
    p = result.params or {}

    navy = colors.HexColor("#0B132B")
    slate = colors.HexColor("#334155")
    light_bg = colors.HexColor("#F1F5F9")
    teal = colors.HexColor("#0F766E")
    border_c = colors.HexColor("#CBD5E1")

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("CT", parent=styles["Heading1"], fontSize=19, leading=23, textColor=colors.white)
    sub_st = ParagraphStyle("CS", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#99F6E4"))
    sec_st = ParagraphStyle("CSec", parent=styles["Heading2"], fontSize=11.5, leading=15, textColor=navy, spaceBefore=12, spaceAfter=6)
    body_st = ParagraphStyle("CB", parent=styles["Normal"], fontSize=9, leading=13, textColor=slate)
    disc_st = ParagraphStyle("CD", parent=styles["Normal"], fontSize=8.5, leading=12, textColor=colors.HexColor("#78350F"))

    doc = SimpleDocTemplate(
        str(dest),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="CardioInsight ECG Analysis Report",
    )
    story: List[Any] = []

    hdr = Table(
        [
            [Paragraph("CARDIOINSIGHT", title_st)],
            [Paragraph("ECG Signal Abnormality Detection — 3-State Viterbi DP Report", sub_st)],
        ],
        colWidths=[7.3 * inch],
    )
    hdr.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
                ("LINEBELOW", (0, -1), (-1, -1), 3, teal),
            ]
        )
    )
    story.append(hdr)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Run Summary & DP Configuration", sec_st))
    meta_tbl = Table(
        [
            ["Input Source", result.display_source, "Run Date", result.analysis_date],
            [
                "Sampling Rate",
                f"{result.sampling_rate:.1f} Hz" if result.sampling_rate is not None else "N/A",
                "Average HR",
                f"{result.avg_hr_bpm:.1f} BPM" if result.avg_hr_bpm is not None else "N/A",
            ],
            ["Switch Penalty (λ)", str(p.get("switch_penalty", "N/A")), "Sigma BPM (σ)", str(p.get("sigma_bpm", "N/A"))],
            ["HR Source", str(p.get("hr_source", "N/A")), "Detected R-Peaks", f"{len(result.r_peaks):,}" if result.r_peaks is not None else "N/A"],
        ],
        colWidths=[1.5 * inch, 2.15 * inch, 1.5 * inch, 2.15 * inch],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("BACKGROUND", (2, 0), (2, -1), light_bg),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_c),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_tbl)

    story.append(Paragraph("Per-State Window Classification Counts", sec_st))
    c_rows = [["State ID", "State Name", "Window Count", "Share (%)"]]
    for idx, n in enumerate(names):
        cv = counts.get(n, 0)
        pct = (cv / total * 100.0) if total > 0 else 0.0
        c_rows.append([str(idx), n, f"{cv:,}", f"{pct:.1f}%"])
    c_rows.append(["—", "Total Classified", f"{total:,}", "100.0%" if total > 0 else "0.0%"])

    c_tbl = Table(c_rows, colWidths=[1.1 * inch, 3.0 * inch, 1.6 * inch, 1.6 * inch])
    c_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, -1), (-1, -1), light_bg),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (3, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, border_c),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(c_tbl)
    story.append(Spacer(1, 10))

    img = RLImage(_render_summary_chart_png(result, chart_mode=chart_mode), width=5.6 * inch, height=2.8 * inch)
    img.hAlign = "CENTER"
    story.append(img)

    abn_rows = _extract_abnormal_rows(result)
    story.append(Paragraph("Abnormal Windows Sample (State ≠ 0)", sec_st))
    if not abn_rows:
        story.append(Paragraph("No abnormal windows were detected in the classified sequence.", body_st))
    else:
        shown = abn_rows[:_MAX_PDF_ABNORMAL_ROWS]
        if len(abn_rows) > _MAX_PDF_ABNORMAL_ROWS:
            story.append(
                Paragraph(
                    f"Showing first {_MAX_PDF_ABNORMAL_ROWS} of {len(abn_rows):,} abnormal windows. "
                    "Export CSV for the complete window-level dataset.",
                    body_st,
                )
            )
            story.append(Spacer(1, 4))
        a_tbl = Table(
            [["Window Index", "Sample Range", "Classified State", "State Score"], *shown],
            colWidths=[1.3 * inch, 2.2 * inch, 2.2 * inch, 1.6 * inch],
        )
        a_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), teal),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ALIGN", (0, 0), (1, -1), "CENTER"),
                    ("ALIGN", (3, 0), (3, -1), "RIGHT"),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_c),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(a_tbl)

    story.append(Spacer(1, 14))
    disc = Table(
        [[Paragraph(f"<b>Educational Disclaimer:</b> {EDUCATIONAL_DISCLAIMER}", disc_st)]],
        colWidths=[7.3 * inch],
    )
    disc.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#D97706")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disc)

    doc.build(story)
    return dest


# ---------------------------------------------------------------------------
# Export Page UI
# ---------------------------------------------------------------------------
class ExportPage(QScrollArea):
    """GUI page for exporting CSV datasets and ReportLab PDF summary reports."""

    def __init__(self, app: CardioInsightApp, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._is_exporting: bool = False
        self._chart_mode: str = "bar"

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        self._banner = StatusBanner(
            kind="info",
            title="Export Controls",
            message=(
                "Export buttons remain disabled until real analysis results are loaded. "
                "Reports include metadata, DP parameters, counts, and the disclaimer."
            ),
            dismissible=True,
        )
        root.addWidget(self._banner)

        # Snapshot Card
        snap_card = make_card()
        s_lay = QVBoxLayout(snap_card)
        s_lay.setContentsMargins(16, 14, 16, 16)
        s_lay.setSpacing(10)
        s_lay.addWidget(make_label("Report Snapshot", size=13, bold=True))

        self._empty_snapshot = EmptyStateWidget(
            title="Awaiting Analysis Results",
            message=(
                "No analysis output is available to export yet. Load an ECG input and "
                "run analysis once Members 1 & 2 are connected."
            ),
            glyph="⇩",
            sub=True,
            min_height=170,
        )
        s_lay.addWidget(self._empty_snapshot)

        self._snapshot_box = make_card(sub=True)
        g = QGridLayout(self._snapshot_box)
        g.setContentsMargins(14, 12, 14, 12)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(6)
        self._meta_labels: Dict[str, QLabel] = {}
        for r_i, (k, title) in enumerate(
            (
                ("source", "Input Source"),
                ("date", "Run Date"),
                ("params", "DP Parameters"),
                ("counts", "State Counts"),
                ("abnormal", "Abnormal Windows"),
            )
        ):
            g.addWidget(make_label(f"{title}:", color=TEXT_SECONDARY, size=10, bold=True), r_i, 0)
            v_lbl = make_label("—", color=TEXT_PRIMARY, size=10, mono=(k == "params"), wrap=True)
            g.addWidget(v_lbl, r_i, 1)
            self._meta_labels[k] = v_lbl
        g.setColumnStretch(1, 1)
        self._snapshot_box.setVisible(False)
        s_lay.addWidget(self._snapshot_box)
        root.addWidget(snap_card)

        # Actions Card
        act_card = make_card()
        a_lay = QVBoxLayout(act_card)
        a_lay.setContentsMargins(16, 14, 16, 16)
        a_lay.setSpacing(12)
        a_lay.addWidget(make_label("Generate Report Files", size=13, bold=True))

        cols = QHBoxLayout()
        cols.setSpacing(12)

        # CSV box
        csv_box = make_card(sub=True)
        cb_lay = QVBoxLayout(csv_box)
        cb_lay.setContentsMargins(14, 14, 14, 14)
        cb_lay.setSpacing(8)
        cb_lay.addWidget(make_label("CSV Dataset Export", size=12, bold=True))
        cb_lay.addWidget(
            make_label(
                "Writes metadata headers, DP parameters, state counts, educational "
                "disclaimer, and the full window-level classification table.",
                color=TEXT_SECONDARY,
                size=10,
                wrap=True,
            )
        )
        cb_lay.addStretch(1)
        self._csv_btn = make_button("Export CSV", on_click=self._on_export_csv)
        cb_lay.addWidget(self._csv_btn)
        cols.addWidget(csv_box, 1)

        # PDF box
        pdf_box = make_card(sub=True)
        pb_lay = QVBoxLayout(pdf_box)
        pb_lay.setContentsMargins(14, 14, 14, 14)
        pb_lay.setSpacing(8)
        pb_lay.addWidget(make_label("ReportLab PDF Report", size=12, bold=True))
        pb_lay.addWidget(
            make_label(
                "Generates a formatted PDF with summary tables, embedded Matplotlib "
                "chart, sample abnormal windows (up to 50), and disclaimer.",
                color=TEXT_SECONDARY,
                size=10,
                wrap=True,
            )
        )
        mode_row = QHBoxLayout()
        mode_row.addWidget(make_label("Chart Style:", color=TEXT_SECONDARY, size=10, bold=True))
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        b_btn = QPushButton("Bar Chart")
        b_btn.setObjectName("SegmentButton")
        b_btn.setCheckable(True)
        b_btn.setChecked(True)
        b_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        d_btn = QPushButton("Donut Chart")
        d_btn.setObjectName("SegmentButton")
        d_btn.setCheckable(True)
        d_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        grp.addButton(b_btn)
        grp.addButton(d_btn)
        b_btn.clicked.connect(lambda: setattr(self, "_chart_mode", "bar"))
        d_btn.clicked.connect(lambda: setattr(self, "_chart_mode", "donut"))
        mode_row.addWidget(b_btn)
        mode_row.addWidget(d_btn)
        mode_row.addStretch(1)
        pb_lay.addLayout(mode_row)
        self._pdf_btn = make_button("Export PDF", primary=True, on_click=self._on_export_pdf)
        pb_lay.addWidget(self._pdf_btn)
        cols.addWidget(pdf_box, 1)

        a_lay.addLayout(cols)

        self._progress_lbl = make_label("", color=TEXT_SECONDARY, size=10)
        self._progress_lbl.setVisible(False)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setFixedHeight(7)
        self._progress_bar.setVisible(False)
        a_lay.addWidget(self._progress_lbl)
        a_lay.addWidget(self._progress_bar)
        root.addWidget(act_card)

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

    def on_state_changed(self) -> None:
        result = self.app.state_store.analysis_result
        if result is None or result.error:
            self._snapshot_box.setVisible(False)
            self._empty_snapshot.setVisible(True)
            self._csv_btn.setEnabled(False)
            self._pdf_btn.setEnabled(False)
            return

        self._empty_snapshot.setVisible(False)
        self._snapshot_box.setVisible(True)
        if not self._is_exporting:
            self._csv_btn.setEnabled(True)
            self._pdf_btn.setEnabled(True)

        names = (
            list(result.state_names)
            if len(result.state_names) == 3
            else list(DEFAULT_STATE_NAMES)
        )
        counts = compute_state_counts(result.optimal_path, names)
        p = result.params or {}
        self._meta_labels["source"].setText(result.display_source)
        self._meta_labels["date"].setText(result.analysis_date)
        self._meta_labels["params"].setText(
            f"switch_penalty={p.get('switch_penalty', '—')}, "
            f"sigma_bpm={p.get('sigma_bpm', '—')}, hr_source={p.get('hr_source', '—')}"
        )
        self._meta_labels["counts"].setText(
            "   |   ".join(f"{n}: {counts.get(n, 0):,}" for n in names)
        )
        self._meta_labels["abnormal"].setText(f"{len(_extract_abnormal_rows(result)):,} window(s)")

    def _on_export_csv(self) -> None:
        result = self.app.state_store.analysis_result
        if result is None or self._is_exporting:
            return
        stem = (result.record_id or "cardioinsight_report").replace(" ", "_")
        dest, _flt = QFileDialog.getSaveFileName(
            self, "Save CardioInsight CSV Report", f"{stem}_dp_report.csv", "CSV Files (*.csv);;All Files (*)"
        )
        if not dest:
            return
        self._set_exporting(True, "Exporting CSV report...")

        def _worker() -> None:
            try:
                saved = export_results_csv(result, dest)
            except Exception as exc:
                self.app.run_on_ui(lambda e=exc: self._on_export_done(False, f"CSV export failed: {e}"))
            else:
                self.app.run_on_ui(lambda p=saved: self._on_export_done(True, f"CSV saved to:\n{p}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_export_pdf(self) -> None:
        result = self.app.state_store.analysis_result
        if result is None or self._is_exporting:
            return
        stem = (result.record_id or "cardioinsight_report").replace(" ", "_")
        dest, _flt = QFileDialog.getSaveFileName(
            self, "Save CardioInsight PDF Report", f"{stem}_dp_report.pdf", "PDF Files (*.pdf);;All Files (*)"
        )
        if not dest:
            return
        mode = self._chart_mode
        self._set_exporting(True, "Generating ReportLab PDF report...")

        def _worker() -> None:
            try:
                saved = export_results_pdf(result, dest, chart_mode=mode)
            except Exception as exc:
                self.app.run_on_ui(lambda e=exc: self._on_export_done(False, f"PDF export failed: {e}"))
            else:
                self.app.run_on_ui(lambda p=saved: self._on_export_done(True, f"PDF saved to:\n{p}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _set_exporting(self, busy: bool, message: str) -> None:
        self._is_exporting = busy
        self._csv_btn.setEnabled(not busy)
        self._pdf_btn.setEnabled(not busy)
        self._progress_lbl.setText(message)
        self._progress_lbl.setVisible(busy)
        self._progress_bar.setVisible(busy)

    def _on_export_done(self, ok: bool, message: str) -> None:
        self._set_exporting(False, "")
        self.on_state_changed()
        self._banner.set_content("success" if ok else "error", "Export Complete" if ok else "Export Error", message)
        self._banner.setVisible(True)