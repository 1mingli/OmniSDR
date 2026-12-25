# -*- coding: utf-8 -*-
"""OmniSDR entry point."""

import sys
from pathlib import Path

# Ensure app root is on sys.path when launched directly from source
if not getattr(sys, "frozen", False):
    APP_ROOT = Path(__file__).resolve().parent
    if str(APP_ROOT) not in sys.path:
        sys.path.insert(0, str(APP_ROOT))

from PyQt5 import QtCore, QtGui, QtWidgets
from core.paths import APP_DIR, RESOURCE_DIR
from ui.main_window import MainWindow
from ui.widgets import MacDarkProxyStyle, apply_macos_dark_palette


def _load_app_icon() -> QtGui.QIcon | None:
    for cand in (
        RESOURCE_DIR / "assets" / "omnisdr.ico",
        APP_DIR / "assets" / "omnisdr.ico",
    ):
        if cand.is_file():
            return QtGui.QIcon(str(cand))
    return None


def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("OmniSDR")
    icon = _load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    base_style = QtWidgets.QStyleFactory.create("Fusion")
    if base_style is not None:
        app.setStyle(MacDarkProxyStyle(base_style))
    apply_macos_dark_palette(app)
    win = MainWindow()
    if icon is not None:
        win.setWindowIcon(icon)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
