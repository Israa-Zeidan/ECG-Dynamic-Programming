"""Main CardioInsight PySide6 window, sidebar navigation, and shared state store.

All 7 pages communicate exclusively through:
    - ``app.state_store``
    - ``app.update_state(**kwargs)``
    - ``app.set_status(status, detail="")``
    - ``app.run_on_ui(callback)`` (thread-safe Qt signal dispatch)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QCloseEvent, QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.backend_adapter import (
    AnalysisResult,
    DEFAULT_DP_PARAMS,
    get_missing_backend_modules,
    is_backend_available,
)
from gui.theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_SOFT_BG,
    APP_SUBTITLE,
    APP_TITLE,
    BG_CARD_ALT,
    BG_MAIN,
    BORDER_SUBTLE,
    EDUCATIONAL_DISCLAIMER,
    HEADER_HEIGHT,
    SIDEBAR_WIDTH,
    STATUS_BADGE_STYLES,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW_DEFAULT_HEIGHT,
    WINDOW_DEFAULT_WIDTH,
    WINDOW_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
    WINDOW_TITLE,
    PillBadge,
    StatusBanner,
    make_card,
    make_label,
)

NAV_ITEMS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "dashboard",
        "Dashboard",
        "Overview Dashboard",
        "Project status, active ECG input, and 3-state DP metrics",
        "⊞",
    ),
    (
        "upload",
        "Upload ECG",
        "ECG Input & DP Parameters",
        "Load a CSV file or local MIT-BIH record and configure Viterbi parameters",
        "⇧",
    ),
    (
        "visualization",
        "Signal Visualization",
        "ECG Signal Visualization",
        "Inspect raw, filtered waveforms, R-peaks, and DP window overlays",
        "∿",
    ),
    (
        "dp_analysis",
        "DP Analysis",
        "3-State Viterbi DP Analysis",
        "Window-based dynamic programming scores, predecessors, and winning states",
        "▦",
    ),
    (
        "backtracking",
        "Backtracking",
        "Optimal Path Backtracking",
        "Step backward through predecessor links to inspect the recovered sequence",
        "⟲",
    ),
    (
        "results",
        "Results",
        "Classification Results Summary",
        "State distribution charts and abnormal window listing",
        "◔",
    ),
    (
        "export",
        "Export Report",
        "Export Analysis Report",
        "Generate CSV datasets and formatted ReportLab PDF summaries",
        "⇩",
    ),
)

_PAGE_SPECS: Dict[str, Tuple[str, str]] = {
    "dashboard": ("gui.dashboard_page", "DashboardPage"),
    "upload": ("gui.upload_page", "UploadPage"),
    "visualization": ("gui.visualization_page", "VisualizationPage"),
    "dp_analysis": ("gui.dp_analysis_page", "DPAnalysisPage"),
    "backtracking": ("gui.backtracking_page", "BacktrackingPage"),
    "results": ("gui.results_page", "ResultsPage"),
    "export": ("gui.export_report", "ExportPage"),
}


@dataclass
class AppState:
    """Shared reactive state store passed across all 7 CardioInsight pages."""

    csv_preview: Optional[Dict[str, Any]] = None
    selected_source_type: str = "csv"  # "csv" or "mitbih"
    selected_source_value: Optional[str] = None
    dp_params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_DP_PARAMS))
    analysis_result: Optional[AnalysisResult] = None
    status: str = "No Data"
    status_detail: str = ""
    backend_connected: bool = False
    missing_modules: List[str] = field(default_factory=list)

    @property
    def active_source_label(self) -> str:
        if self.selected_source_value:
            if self.selected_source_type == "mitbih":
                return f"MIT-BIH {self.selected_source_value}"
            return Path(self.selected_source_value).name
        if self.analysis_result is not None:
            return self.analysis_result.display_source
        return "No file loaded"


class _HeartbeatEmblem(QWidget):
    """Crisp vector ECG pulse mark drawn with QPainter (zero external images)."""

    def __init__(self, size: int = 38, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        s = float(self.width())
        painter.setBrush(QColor(ACCENT_SOFT_BG))
        painter.setPen(QPen(QColor(ACCENT), 1.4))
        painter.drawRoundedRect(1, 1, int(s - 2), int(s - 2), 9, 9)

        poly = QPolygonF(
            [
                QPointF(s * 0.14, s * 0.56),
                QPointF(s * 0.30, s * 0.56),
                QPointF(s * 0.38, s * 0.38),
                QPointF(s * 0.45, s * 0.72),
                QPointF(s * 0.54, s * 0.22),
                QPointF(s * 0.62, s * 0.66),
                QPointF(s * 0.69, s * 0.52),
                QPointF(s * 0.86, s * 0.52),
            ]
        )
        pen = QPen(QColor(ACCENT_HOVER), 2.1)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPolyline(poly)


class CardioInsightApp(QMainWindow):
    """Main PySide6 application shell managing navigation, state, and teardown."""

    _ui_callback_signal = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._is_closing: bool = False
        self._pages: Dict[str, QWidget] = {}
        self._nav_buttons: Dict[str, QPushButton] = {}

        self.state_store = AppState(
            backend_connected=is_backend_available(),
            missing_modules=get_missing_backend_modules(),
        )

        # Queued signal ensures background threads invoke UI callbacks on the main thread.
        self._ui_callback_signal.connect(
            self._invoke_ui_callback, Qt.ConnectionType.QueuedConnection
        )

        self.setWindowTitle(WINDOW_TITLE)
        self.resize(WINDOW_DEFAULT_WIDTH, WINDOW_DEFAULT_HEIGHT)
        self.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

        central = QWidget()
        central.setObjectName("MainArea")
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_sidebar())
        root_layout.addWidget(self._build_main_shell(), 1)

        self.navigate("dashboard")
        self._update_shell_badges()

    # ------------------------------------------------------------------
    # Shell Builders
    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(SIDEBAR_WIDTH)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 16, 12, 14)
        layout.setSpacing(8)

        # Brand Header
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        brand_row.addWidget(_HeartbeatEmblem(38))

        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)
        brand_text.addWidget(make_label(APP_TITLE, color=TEXT_PRIMARY, size=13, bold=True))
        brand_text.addWidget(make_label("ECG & DP Visualizer", color=TEXT_SECONDARY, size=9))
        brand_row.addLayout(brand_text, 1)
        layout.addLayout(brand_row)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background-color: {BORDER_SUBTLE}; border: none;")
        layout.addSpacing(4)
        layout.addWidget(sep)
        layout.addSpacing(4)

        sec_lbl = QLabel("WORKSPACE")
        sec_lbl.setObjectName("SectionLabel")
        sec_lbl.setContentsMargins(6, 0, 0, 2)
        layout.addWidget(sec_lbl)

        for key, label, _ht, _hs, glyph in NAV_ITEMS:
            btn = QPushButton(f"{glyph}   {label}")
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setProperty("active", "false")
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate(k))
            layout.addWidget(btn)
            self._nav_buttons[key] = btn

        layout.addStretch(1)

        # Active Session Summary Card
        session_card = make_card()
        sc_layout = QVBoxLayout(session_card)
        sc_layout.setContentsMargins(10, 10, 10, 10)
        sc_layout.setSpacing(6)

        hdr = QLabel("ACTIVE INPUT")
        hdr.setObjectName("SectionLabel")
        sc_layout.addWidget(hdr)

        self._sidebar_file_pill = PillBadge("No file loaded", font_size=10)
        self._sidebar_file_pill.setMaximumWidth(SIDEBAR_WIDTH - 48)
        sc_layout.addWidget(self._sidebar_file_pill)

        status_row = QHBoxLayout()
        status_row.addWidget(make_label("STATUS", color=TEXT_MUTED, size=9, bold=True))
        status_row.addStretch(1)
        self._sidebar_status_badge = PillBadge("No Data", font_size=9)
        status_row.addWidget(self._sidebar_status_badge)
        sc_layout.addLayout(status_row)

        layout.addWidget(session_card)

        # Educational Disclaimer Footer
        disclaimer = make_label(
            EDUCATIONAL_DISCLAIMER, color=TEXT_MUTED, size=9, wrap=True
        )
        disclaimer.setContentsMargins(2, 4, 2, 0)
        layout.addWidget(disclaimer)
        return sidebar

    def _build_main_shell(self) -> QWidget:
        main_area = QWidget()
        main_area.setObjectName("MainArea")

        col = QVBoxLayout(main_area)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)

        # Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(HEADER_HEIGHT)

        h_row = QHBoxLayout(header)
        h_row.setContentsMargins(18, 8, 18, 8)
        h_row.setSpacing(12)

        title_stack = QVBoxLayout()
        title_stack.setSpacing(1)
        self._header_title_lbl = make_label("Overview Dashboard", color=TEXT_PRIMARY, size=15, bold=True)
        self._header_sub_lbl = make_label(APP_SUBTITLE, color=TEXT_SECONDARY, size=10)
        title_stack.addWidget(self._header_title_lbl)
        title_stack.addWidget(self._header_sub_lbl)
        h_row.addLayout(title_stack, 1)

        self._header_source_badge = PillBadge("Input: No file loaded", font_size=10)
        self._header_backend_badge = PillBadge("Backend Pending", font_size=10)
        h_row.addWidget(self._header_source_badge)
        h_row.addWidget(self._header_backend_badge)
        col.addWidget(header)

        # Page Stack
        self._stack = QStackedWidget()
        self._stack.setObjectName("PageHost")
        col.addWidget(self._stack, 1)
        return main_area

    # ------------------------------------------------------------------
    # Lazy Page Creation & Navigation
    # ------------------------------------------------------------------
    def _ensure_page(self, page_key: str) -> Optional[QWidget]:
        if page_key in self._pages:
            return self._pages[page_key]
        spec = _PAGE_SPECS.get(page_key)
        if spec is None:
            return None
        module_path, class_name = spec
        try:
            module = __import__(module_path, fromlist=[class_name])
            page_cls = getattr(module, class_name)
            widget = page_cls(self)
        except Exception as exc:
            widget = self._make_error_page(module_path, class_name, exc)

        self._pages[page_key] = widget
        self._stack.addWidget(widget)

        hook = getattr(widget, "on_state_changed", None)
        if callable(hook):
            try:
                hook()
            except Exception:
                pass
        return widget

    def _make_error_page(self, module_path: str, class_name: str, error: Exception) -> QWidget:
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(20, 20, 20, 20)
        lay.addWidget(
            StatusBanner(
                kind="error",
                title=f"Unable to load {class_name} ({module_path})",
                message=str(error),
            )
        )
        lay.addStretch(1)
        return container

    def navigate(self, page_key: str) -> None:
        """Lazy-load (if needed) and display the requested workspace page."""
        if self._is_closing:
            return
        widget = self._ensure_page(page_key)
        if widget is None:
            return
        self._stack.setCurrentWidget(widget)

        for key, _label, h_title, h_sub, _glyph in NAV_ITEMS:
            is_active = key == page_key
            btn = self._nav_buttons[key]
            btn.setProperty("active", "true" if is_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            if is_active:
                self._header_title_lbl.setText(h_title)
                self._header_sub_lbl.setText(h_sub)

        hook = getattr(widget, "on_activated", None)
        if callable(hook):
            try:
                hook()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Unified State API (Used by All 7 Pages)
    # ------------------------------------------------------------------
    def update_state(self, **kwargs: Any) -> None:
        """Update one or more fields on ``state_store`` and notify all pages."""
        for key, value in kwargs.items():
            if hasattr(self.state_store, key):
                setattr(self.state_store, key, value)
        self._notify_state_changed()

    def set_status(self, status: str, detail: str = "") -> None:
        """Update status badge text and optional detail string."""
        self.update_state(status=status, status_detail=detail)

    def _notify_state_changed(self) -> None:
        if self._is_closing:
            return
        self._update_shell_badges()
        for page in self._pages.values():
            hook = getattr(page, "on_state_changed", None)
            if callable(hook):
                try:
                    hook()
                except Exception:
                    pass

    def _update_shell_badges(self) -> None:
        src = self.state_store.active_source_label
        short_src = src if len(src) <= 22 else f"{src[:19]}..."
        self._sidebar_file_pill.set_style(
            BG_CARD_ALT,
            BORDER_SUBTLE,
            TEXT_PRIMARY if src != "No file loaded" else TEXT_SECONDARY,
            text=short_src,
        )
        hdr_src = src if len(src) <= 30 else f"{src[:27]}..."
        self._header_source_badge.set_style(
            BG_CARD_ALT,
            BORDER_SUBTLE,
            TEXT_PRIMARY if src != "No file loaded" else TEXT_SECONDARY,
            text=f"Input: {hdr_src}",
        )

        st_text = self.state_store.status
        bg, border, fg = STATUS_BADGE_STYLES.get(
            st_text, ("#161F33", "#334155", "#94A3B8")
        )
        self._sidebar_status_badge.set_style(bg, border, fg, text=st_text)

        if self.state_store.backend_connected:
            self._header_backend_badge.set_style(
                "#0D2B2A", "#115E59", "#5EEAD4", text="Backend Ready"
            )
        else:
            missing_n = len(self.state_store.missing_modules)
            lbl = f"Backend Pending ({missing_n})" if missing_n else "Backend Pending"
            self._header_backend_badge.set_style(
                "#2B1F0B", "#92400E", "#FCD34D", text=lbl
            )

    # ------------------------------------------------------------------
    # Thread-Safe UI Dispatch & Clean Shutdown
    # ------------------------------------------------------------------
    @property
    def is_closing(self) -> bool:
        return self._is_closing

    def run_on_ui(self, callback: Callable[[], None]) -> None:
        """Marshal a callable safely onto the Qt main thread from worker threads."""
        if self._is_closing:
            return
        self._ui_callback_signal.emit(callback)

    def _invoke_ui_callback(self, callback: Any) -> None:
        if not self._is_closing and callable(callback):
            callback()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._is_closing = True
        for page in self._pages.values():
            cleanup = getattr(page, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:
                    pass
        try:
            import matplotlib.pyplot as plt

            plt.close("all")
        except Exception:
            pass
        event.accept()