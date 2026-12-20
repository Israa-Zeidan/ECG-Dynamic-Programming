"""Design system, QSS dark stylesheet, palette, and reusable PySide6 widgets.

Centralizes all colors, typography, spacing, reusable card/banner/KPI/badge
widgets, and dark-theme Matplotlib helpers for CardioInsight (PySide6 / Qt).
Compatible with Python 3.9.6 on macOS and Windows.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Application Metadata & Compliance Copy
# ---------------------------------------------------------------------------
APP_TITLE: str = "CARDIOINSIGHT"
APP_SUBTITLE: str = "ECG Analysis & Dynamic Programming Visualizer"
WINDOW_TITLE: str = f"{APP_TITLE} — {APP_SUBTITLE}"
WINDOW_DEFAULT_WIDTH: int = 1280
WINDOW_DEFAULT_HEIGHT: int = 780
WINDOW_MIN_WIDTH: int = 1024
WINDOW_MIN_HEIGHT: int = 650

EDUCATIONAL_DISCLAIMER: str = (
    "This application is an educational algorithm demonstration and is not "
    "intended for clinical diagnosis or medical decision-making."
)

# ---------------------------------------------------------------------------
# Core Color Palette (Dark Navy / Teal)
# ---------------------------------------------------------------------------
BG_MAIN: str = "#0B132B"
BG_SIDEBAR: str = "#0E1730"
BG_CARD: str = "#111D38"
BG_CARD_ALT: str = "#162447"
BG_INPUT: str = "#0A1124"
BG_HEADER: str = "#0D162E"
BG_HOVER: str = "#1A2B4F"

BORDER_SUBTLE: str = "#1E2E52"
BORDER_STRONG: str = "#2A3F6E"
BORDER_FOCUS: str = "#14B8A6"

ACCENT: str = "#14B8A6"
ACCENT_HOVER: str = "#2DD4BF"
ACCENT_MUTED: str = "#0F766E"
ACCENT_SOFT_BG: str = "#0F2A33"

TEXT_PRIMARY: str = "#F1F5F9"
TEXT_SECONDARY: str = "#94A3B8"
TEXT_MUTED: str = "#64748B"

# ---------------------------------------------------------------------------
# 3-State Dynamic Programming Colors
# ---------------------------------------------------------------------------
STATE_0_COLOR: str = "#2DD4BF"   # Normal — teal/green
STATE_1_COLOR: str = "#F59E0B"   # State 1 — amber
STATE_2_COLOR: str = "#F87171"   # State 2 — coral/red
STATE_NA_COLOR: str = "#64748B"  # Unlabelled / N/A — slate

STATE_COLORS: Dict[Optional[int], str] = {
    0: STATE_0_COLOR,
    1: STATE_1_COLOR,
    2: STATE_2_COLOR,
    None: STATE_NA_COLOR,
}

STATE_SOFT_BG: Dict[Optional[int], str] = {
    0: "#102C32",
    1: "#2A2112",
    2: "#2C1822",
    None: "#161F33",
}

STATE_SOFT_BORDER: Dict[Optional[int], str] = {
    0: "#115E59",
    1: "#92400E",
    2: "#991B1B",
    None: "#334155",
}

# ---------------------------------------------------------------------------
# Semantic Banner & Badge Palettes
# ---------------------------------------------------------------------------
BANNER_PALETTES: Dict[str, Dict[str, str]] = {
    "error": {
        "bg": "#2B1219",
        "border": "#7F1D1D",
        "text": "#FCA5A5",
        "title": "#FECACA",
        "tag": "ERROR",
    },
    "warning": {
        "bg": "#2B1F0B",
        "border": "#92400E",
        "text": "#FCD34D",
        "title": "#FDE68A",
        "tag": "PENDING",
    },
    "success": {
        "bg": "#0D2B2A",
        "border": "#115E59",
        "text": "#5EEAD4",
        "title": "#99F6E4",
        "tag": "READY",
    },
    "info": {
        "bg": "#10203E",
        "border": "#1E3A6E",
        "text": "#93C5FD",
        "title": "#BFDBFE",
        "tag": "INFO",
    },
}

STATUS_BADGE_STYLES: Dict[str, Tuple[str, str, str]] = {
    "No Data": ("#161F33", "#334155", "#94A3B8"),
    "CSV Ready": ("#0D2B2A", "#115E59", "#5EEAD4"),
    "Record Ready": ("#0D2B2A", "#115E59", "#5EEAD4"),
    "Running": ("#10203E", "#1D4ED8", "#93C5FD"),
    "Backend Pending": ("#2B1F0B", "#92400E", "#FCD34D"),
    "Complete": ("#0D2B2A", "#14B8A6", "#5EEAD4"),
    "Error": ("#2B1219", "#7F1D1D", "#FCA5A5"),
}

SIDEBAR_WIDTH: int = 228
HEADER_HEIGHT: int = 64

FONT_FAMILY: str = "-apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO_FAMILY: str = "Menlo, Consolas, 'SF Mono', 'Courier New', monospace"


# ---------------------------------------------------------------------------
# Color Helpers
# ---------------------------------------------------------------------------
def get_state_color(state_id: Optional[int]) -> str:
    """Return canonical hex color for DP state 0, 1, 2, or unlabelled."""
    if state_id in STATE_COLORS:
        return STATE_COLORS[state_id]
    try:
        parsed = int(state_id)  # type: ignore[arg-type]
        return STATE_COLORS.get(parsed, STATE_NA_COLOR)
    except (TypeError, ValueError):
        return STATE_NA_COLOR


def get_state_soft_bg(state_id: Optional[int]) -> str:
    """Return a subtle tinted dark surface background for the given DP state."""
    if state_id in STATE_SOFT_BG:
        return STATE_SOFT_BG[state_id]
    try:
        parsed = int(state_id)  # type: ignore[arg-type]
        return STATE_SOFT_BG.get(parsed, STATE_SOFT_BG[None])
    except (TypeError, ValueError):
        return STATE_SOFT_BG[None]


def get_state_soft_border(state_id: Optional[int]) -> str:
    """Return a subtle tinted border color for the given DP state."""
    if state_id in STATE_SOFT_BORDER:
        return STATE_SOFT_BORDER[state_id]
    try:
        parsed = int(state_id)  # type: ignore[arg-type]
        return STATE_SOFT_BORDER.get(parsed, STATE_SOFT_BORDER[None])
    except (TypeError, ValueError):
        return STATE_SOFT_BORDER[None]


# ---------------------------------------------------------------------------
# Application Palette & Global QSS Stylesheet
# ---------------------------------------------------------------------------
GLOBAL_QSS: str = f"""
QWidget {{
    color: {TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
    font-size: 12px;
}}

QMainWindow, QWidget#MainArea, QWidget#PageHost {{
    background-color: {BG_MAIN};
}}

QFrame#Sidebar {{
    background-color: {BG_SIDEBAR};
    border-right: 1px solid {BORDER_SUBTLE};
}}

QFrame#HeaderBar {{
    background-color: {BG_HEADER};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

QFrame#Card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 12px;
}}

QFrame#SubCard {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
}}

QScrollArea {{
    background-color: {BG_MAIN};
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background-color: {BG_MAIN};
}}

QScrollBar:vertical {{
    background: {BG_INPUT};
    width: 10px;
    margin: 0px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    min-height: 28px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{
    background: {ACCENT_MUTED};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    background: {BG_INPUT};
    height: 10px;
    margin: 0px;
    border-radius: 5px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG};
    min-width: 28px;
    border-radius: 5px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {ACCENT_MUTED};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

QPushButton#NavButton {{
    background-color: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 8px;
    padding: 9px 12px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#NavButton:hover {{
    background-color: {BG_HOVER};
    color: {TEXT_PRIMARY};
}}
QPushButton#NavButton[active="true"] {{
    background-color: {ACCENT_SOFT_BG};
    color: {TEXT_PRIMARY};
    border-left: 3px solid {ACCENT};
    font-weight: 700;
}}

QPushButton#PrimaryButton {{
    background-color: {ACCENT};
    color: #062020;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 700;
    font-size: 12px;
}}
QPushButton#PrimaryButton:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton#PrimaryButton:disabled {{
    background-color: #1E3A42;
    color: {TEXT_MUTED};
}}

QPushButton#SecondaryButton {{
    background-color: {BG_CARD_ALT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
    font-size: 12px;
}}
QPushButton#SecondaryButton:hover {{
    background-color: {BG_HOVER};
    border-color: {BORDER_STRONG};
}}
QPushButton#SecondaryButton:disabled {{
    background-color: {BG_INPUT};
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}

QPushButton#SegmentButton {{
    background-color: {BG_INPUT};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 7px;
    padding: 6px 14px;
    font-weight: 600;
    font-size: 11px;
}}
QPushButton#SegmentButton:hover {{
    background-color: {BG_HOVER};
    color: {TEXT_PRIMARY};
}}
QPushButton#SegmentButton:checked {{
    background-color: {ACCENT};
    color: #062020;
    border-color: {ACCENT};
}}

QLineEdit, QComboBox {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 6px 10px;
    selection-background-color: {ACCENT_MUTED};
}}
QLineEdit:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox:disabled, QLineEdit:disabled {{
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: {ACCENT_MUTED};
    selection-color: {TEXT_PRIMARY};
    outline: 0;
}}

QCheckBox {{
    spacing: 7px;
    color: {TEXT_PRIMARY};
    font-size: 11px;
}}
QCheckBox:disabled {{
    color: {TEXT_MUTED};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER_STRONG};
    background-color: {BG_INPUT};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}

QProgressBar {{
    background-color: {BG_CARD_ALT};
    border: none;
    border-radius: 4px;
    height: 7px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 4px;
}}

QTableWidget {{
    background-color: {BG_CARD};
    alternate-background-color: #0E1833;
    color: {TEXT_PRIMARY};
    gridline-color: {BORDER_SUBTLE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    selection-background-color: {ACCENT_MUTED};
    selection-color: {TEXT_PRIMARY};
    font-size: 11px;
}}
QHeaderView::section {{
    background-color: {BG_SIDEBAR};
    color: {TEXT_SECONDARY};
    padding: 7px 8px;
    border: none;
    border-right: 1px solid {BORDER_SUBTLE};
    border-bottom: 1px solid {BORDER_SUBTLE};
    font-weight: 700;
    font-size: 11px;
}}
QTableCornerButton::section {{
    background-color: {BG_SIDEBAR};
    border: none;
}}

QPlainTextEdit, QTextEdit {{
    background-color: {BG_INPUT};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 8px;
    font-family: {MONO_FAMILY};
    font-size: 11px;
}}

QLabel#MutedLabel {{
    color: {TEXT_MUTED};
}}
QLabel#SecondaryLabel {{
    color: {TEXT_SECONDARY};
}}
QLabel#SectionLabel {{
    color: {TEXT_MUTED};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
}}
QLabel#CardTitle {{
    color: {TEXT_PRIMARY};
    font-size: 13px;
    font-weight: 700;
}}
QLabel#MonoLabel {{
    font-family: {MONO_FAMILY};
    font-size: 11px;
}}
"""


def apply_app_theme(app: QApplication) -> None:
    """Apply dark Fusion palette and global QSS so macOS and Windows match."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG_MAIN))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Base, QColor(BG_INPUT))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_CARD))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Button, QColor(BG_CARD_ALT))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT_MUTED))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG_SIDEBAR))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_PRIMARY))
    app.setPalette(palette)
    app.setStyleSheet(GLOBAL_QSS)


# ---------------------------------------------------------------------------
# Reusable Widget Helpers
# ---------------------------------------------------------------------------
def make_card(parent: Optional[QWidget] = None, sub: bool = False) -> QFrame:
    """Create a rounded navy surface card frame."""
    frame = QFrame(parent)
    frame.setObjectName("SubCard" if sub else "Card")
    return frame


def make_label(
    text: str = "",
    color: str = TEXT_PRIMARY,
    size: int = 12,
    bold: bool = False,
    mono: bool = False,
    wrap: bool = False,
    align: Optional[Qt.AlignmentFlag] = None,
) -> QLabel:
    """Create a styled QLabel cleanly without heavy inline QSS duplication."""
    lbl = QLabel(text)
    lbl.setWordWrap(wrap)
    if align is not None:
        lbl.setAlignment(align)
    font = QFont()
    if mono:
        font.setFamilies(["Menlo", "Consolas", "SF Mono", "Courier New"])
    font.setPointSize(size)
    font.setBold(bold)
    lbl.setFont(font)
    lbl.setStyleSheet(f"color: {color}; background: transparent; border: none;")
    return lbl


def make_button(
    text: str,
    primary: bool = False,
    on_click: Optional[Callable[[], None]] = None,
    min_width: int = 0,
) -> QPushButton:
    """Create a themed Primary or Secondary QPushButton."""
    btn = QPushButton(text)
    btn.setObjectName("PrimaryButton" if primary else "SecondaryButton")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if min_width > 0:
        btn.setMinimumWidth(min_width)
    if on_click is not None:
        btn.clicked.connect(on_click)
    return btn


class PillBadge(QLabel):
    """Compact rounded pill badge with border and dynamic tone switching."""

    def __init__(
        self,
        text: str,
        fg_color: str = BG_CARD_ALT,
        border_color: str = BORDER_SUBTLE,
        text_color: str = TEXT_SECONDARY,
        font_size: int = 10,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._font_size = font_size
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_style(fg_color, border_color, text_color, text=text)

    def set_style(
        self,
        fg_color: str,
        border_color: str,
        text_color: str,
        text: Optional[str] = None,
    ) -> None:
        if text is not None:
            self.setText(text)
        self.setStyleSheet(
            f"background-color: {fg_color};"
            f"color: {text_color};"
            f"border: 1px solid {border_color};"
            f"border-radius: 10px;"
            f"padding: 2px 9px;"
            f"font-size: {self._font_size}px;"
            f"font-weight: 700;"
        )


class StatusBanner(QFrame):
    """Reusable inline status banner (error / warning / success / info)."""

    dismissed = Signal()

    def __init__(
        self,
        kind: str = "info",
        title: str = "",
        message: str = "",
        dismissible: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._kind = kind

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)

        self.tag_label = QLabel("")
        self.tag_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tag_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row.addWidget(self.tag_label, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        self.title_label = QLabel("")
        self.title_label.setWordWrap(True)
        self.message_label = QLabel("")
        self.message_label.setWordWrap(True)
        text_col.addWidget(self.title_label)
        text_col.addWidget(self.message_label)
        row.addLayout(text_col, 1)

        self.dismiss_btn: Optional[QPushButton] = None
        if dismissible:
            btn = QPushButton("×")
            btn.setFixedSize(24, 24)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(self._on_dismiss)
            row.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
            self.dismiss_btn = btn

        self.set_content(kind, title, message)

    def _on_dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()

    def set_content(self, kind: str, title: str, message: str) -> None:
        palette = BANNER_PALETTES.get(kind, BANNER_PALETTES["info"])
        self._kind = kind
        self.setStyleSheet(
            f"StatusBanner {{"
            f"background-color: {palette['bg']};"
            f"border: 1px solid {palette['border']};"
            f"border-radius: 10px;"
            f"}}"
        )
        self.tag_label.setText(palette["tag"])
        self.tag_label.setStyleSheet(
            f"background-color: {palette['border']};"
            f"color: {palette['title']};"
            f"border: none;"
            f"border-radius: 5px;"
            f"padding: 2px 7px;"
            f"font-size: 9px;"
            f"font-weight: 800;"
        )
        self.title_label.setText(title)
        self.title_label.setVisible(bool(title))
        self.title_label.setStyleSheet(
            f"color: {palette['title']}; font-size: 12px; font-weight: 700; "
            f"background: transparent; border: none;"
        )
        self.message_label.setText(message)
        self.message_label.setVisible(bool(message))
        self.message_label.setStyleSheet(
            f"color: {palette['text']}; font-size: 11px; "
            f"background: transparent; border: none;"
        )
        if self.dismiss_btn is not None:
            self.dismiss_btn.setStyleSheet(
                f"QPushButton {{ background: transparent; color: {palette['title']}; "
                f"border: none; border-radius: 5px; font-size: 14px; font-weight: 700; }}"
                f"QPushButton:hover {{ background-color: {palette['border']}; }}"
            )


class KpiCard(QFrame):
    """Dashboard/Results KPI card with accent bar, title, value, and subtitle."""

    def __init__(
        self,
        label: str,
        value: str = "Awaiting data",
        subtitle: str = "No analysis run yet",
        accent_color: str = ACCENT,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(4)

        bar = QFrame()
        bar.setFixedHeight(3)
        bar.setStyleSheet(
            f"background-color: {accent_color}; border: none; border-radius: 2px;"
        )
        layout.addWidget(bar)
        layout.addSpacing(4)

        self.title_label = make_label(label.upper(), color=TEXT_SECONDARY, size=10, bold=True)
        self.value_label = make_label(
            value,
            color=TEXT_PRIMARY if value != "Awaiting data" else TEXT_MUTED,
            size=17,
            bold=True,
        )
        self.subtitle_label = make_label(subtitle, color=TEXT_MUTED, size=10, wrap=True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)
        layout.addStretch(1)

    def set_data(
        self,
        value: str,
        subtitle: Optional[str] = None,
        value_color: Optional[str] = None,
        title: Optional[str] = None,
    ) -> None:
        if title is not None:
            self.title_label.setText(title.upper())
        self.value_label.setText(value)
        color = value_color if value_color is not None else (
            TEXT_MUTED if value == "Awaiting data" else TEXT_PRIMARY
        )
        self.value_label.setStyleSheet(
            f"color: {color}; background: transparent; border: none;"
        )
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)


class EmptyStateWidget(QFrame):
    """Honest, calm empty-state placeholder panel shown before data is loaded."""

    def __init__(
        self,
        title: str = "Awaiting data",
        message: str = "Load a CSV or MIT-BIH record and run analysis to view results.",
        glyph: str = "○",
        sub: bool = False,
        min_height: int = 180,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard" if sub else "Card")
        self.setMinimumHeight(min_height)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(6)
        layout.addStretch(1)

        glyph_lbl = make_label(
            glyph, color=ACCENT, size=26, bold=True, align=Qt.AlignmentFlag.AlignCenter
        )
        title_lbl = make_label(
            title, color=TEXT_PRIMARY, size=14, bold=True, align=Qt.AlignmentFlag.AlignCenter
        )
        msg_lbl = make_label(
            message,
            color=TEXT_SECONDARY,
            size=11,
            wrap=True,
            align=Qt.AlignmentFlag.AlignCenter,
        )
        msg_lbl.setMaximumWidth(540)

        layout.addWidget(glyph_lbl)
        layout.addWidget(title_lbl)
        layout.addWidget(msg_lbl, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)


# ---------------------------------------------------------------------------
# Matplotlib Dark Theme Helpers (Qt)
# ---------------------------------------------------------------------------
def apply_mpl_dark_theme(
    figure: Any,
    axes: Any,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    grid: bool = True,
) -> None:
    """Apply CardioInsight dark navy/teal styling to a Matplotlib Figure/Axes."""
    figure.patch.set_facecolor(BG_CARD)

    if hasattr(axes, "set_facecolor"):
        axes_list: List[Any] = [axes]
    else:
        axes_list = list(axes)

    for ax in axes_list:
        ax.set_facecolor(BG_INPUT)
        for spine_name, spine in ax.spines.items():
            if spine_name in ("top", "right"):
                spine.set_color(BORDER_SUBTLE)
                spine.set_linewidth(0.8)
            else:
                spine.set_color(BORDER_STRONG)
                spine.set_linewidth(1.0)

        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, which="both")
        ax.xaxis.label.set_color(TEXT_SECONDARY)
        ax.yaxis.label.set_color(TEXT_SECONDARY)
        ax.title.set_color(TEXT_PRIMARY)

        if grid:
            ax.grid(True, which="major", color="#1A2947", linewidth=0.8, alpha=0.85)
            ax.minorticks_on()
            ax.grid(True, which="minor", color="#13203A", linewidth=0.45, alpha=0.55)
            ax.set_axisbelow(True)
        else:
            ax.grid(False)

        legend = ax.get_legend()
        if legend is not None:
            style_mpl_legend(legend)

    if axes_list:
        primary = axes_list[0]
        if title:
            primary.set_title(title, fontsize=11, fontweight="bold", color=TEXT_PRIMARY, pad=10)
        if xlabel:
            primary.set_xlabel(xlabel, fontsize=9, color=TEXT_SECONDARY, labelpad=6)
        if ylabel:
            primary.set_ylabel(ylabel, fontsize=9, color=TEXT_SECONDARY, labelpad=6)


def style_mpl_legend(legend: Any) -> None:
    """Style a Matplotlib Legend object to match CardioInsight dark cards."""
    frame = legend.get_frame()
    frame.set_facecolor(BG_SIDEBAR)
    frame.set_edgecolor(BORDER_SUBTLE)
    frame.set_linewidth(0.8)
    frame.set_alpha(0.92)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)
        text.set_fontsize(8.5)


def style_mpl_qt_toolbar(toolbar: QWidget) -> None:
    """Apply dark navy QSS styling to a Matplotlib NavigationToolbar2QT."""
    toolbar.setStyleSheet(
        f"QToolBar {{"
        f"  background-color: {BG_SIDEBAR};"
        f"  border: 1px solid {BORDER_SUBTLE};"
        f"  border-radius: 8px;"
        f"  spacing: 4px;"
        f"  padding: 3px 6px;"
        f"}}"
        f"QToolButton {{"
        f"  background-color: {BG_CARD_ALT};"
        f"  color: {TEXT_PRIMARY};"
        f"  border: 1px solid {BORDER_SUBTLE};"
        f"  border-radius: 5px;"
        f"  padding: 4px;"
        f"}}"
        f"QToolButton:hover {{"
        f"  background-color: {BG_HOVER};"
        f"  border-color: {ACCENT};"
        f"}}"
        f"QToolButton:checked {{"
        f"  background-color: {ACCENT_MUTED};"
        f"  border-color: {ACCENT};"
        f"}}"
        f"QLabel {{"
        f"  color: {TEXT_SECONDARY};"
        f"  background: transparent;"
        f"  padding-left: 6px;"
        f"  font-size: 11px;"
        f"}}"
    )
    