"""CardioInsight PySide6 (Qt) desktop GUI package (Member 3 contribution).

Runs reliably on Python 3.9.6 (macOS, bypassing Apple Tk 8.5) and Windows.
All backend ECG processing and 3-state Viterbi dynamic programming logic
belongs to Members 1 and 2 and is accessed exclusively through
:mod:`gui.backend_adapter`.
"""

from __future__ import annotations

__version__ = "2.0.0"
__all__ = ["__version__"]