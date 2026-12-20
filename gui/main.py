"""PySide6 (Qt) launch entry point for CardioInsight.

Supports both execution styles from inside ``proj2/``:
    python3 gui/main.py
    python3 -m gui.main

Bypasses Tkinter / Apple Tk 8.5 completely so it renders crisply on
Python 3.9.6 macOS and on Windows.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import traceback

# Ensure proj2/ is on sys.path before importing gui.* regardless of launch style.
PROJECT_DIR: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def main() -> int:
    """Configure QtAgg Matplotlib backend, apply dark theme, and launch app."""
    try:
        # Force QtAgg BEFORE any Matplotlib backend import so Qt is used everywhere.
        os.environ.setdefault("MPLBACKEND", "QtAgg")
        import matplotlib

        matplotlib.use("QtAgg")

        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        from gui.app import CardioInsightApp
        from gui.theme import APP_TITLE, apply_app_theme

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        qt_app = QApplication(sys.argv)
        qt_app.setApplicationName(APP_TITLE)
        apply_app_theme(qt_app)

        window = CardioInsightApp()
        window.show()
        window.raise_()
        window.activateWindow()
        return int(qt_app.exec())
    except Exception:
        print("\n[CardioInsight] Unexpected startup error:\n", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())