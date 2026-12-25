# -*- coding: utf-8 -*-
"""Unified application & bundled-resource paths supporting both source runs and PyInstaller frozen builds."""

from pathlib import Path
import sys


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


# Writable user-facing application directory (next to OmniSDR.exe when frozen, or project root from source)
APP_DIR: Path = (
    Path(sys.executable).resolve().parent
    if is_frozen()
    else Path(__file__).resolve().parent.parent
)

# Read-only bundled resources directory (_internal / _MEIPASS when frozen, or project root from source)
RESOURCE_DIR: Path = (
    Path(getattr(sys, "_MEIPASS", APP_DIR)).resolve()
    if is_frozen()
    else APP_DIR
)
