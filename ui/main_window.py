# -*- coding: utf-8 -*-
"""OmniSDR Main Window — Dual-Mode Architecture:
  - Mode 1 (RADIO): Multi-mode SDR receiver (WFM/NFM/AM/CW/DMR), live Spectrum/Waterfall & Activity Heatmap
  - Mode 2 (ADSB) : Dedicated 1090 MHz Aircraft ADS-B Radar with interactive map, dedicated sidebar & flight table
"""

import html
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from core.audio_out import list_audio_output_devices, play_wav_file_async, stop_wav_file_playback
from core.bandplan import CATEGORY_BORDER, CATEGORY_COLORS, describe_freq_band, query_visible_bands
from core.engine import OmniSdrEngine
from core.iq_file_source import inspect_iq_file
from core.sdr_device import SUPPORTED_RATES
from core.settings import SETTINGS_PATH, load_settings, save_settings
from ui.adsb_map import AdsbMapWidget
from ui.icons import make_icon
from ui.widgets import (
    CollapsibleSection,
    ComboChevronFilter,
    FrequencyDisplayWidget,
    MacDarkProxyStyle,
    SpectrumViewBox,
    apply_macos_dark_palette,
    make_mono_font,
    pick_mono_family,
    style_combobox_popup,
)

# Refined macOS Dark Pro Palette (#141518 canvas / #1C1D21 chrome / #202126 card / #0A84FF accent)
MACOS_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #141518;
    color: #E5E5EA;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
    font-size: 12px;
}
QToolTip {
    background-color: #24262E;
    color: #F2F2F7;
    border: 1px solid #3A3D48;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
}
QFrame#topBar {
    background-color: #1C1D21;
    border-bottom: 1px solid #2A2C34;
}
QFrame#toolbarSep {
    background-color: #2E3038;
    border: none;
}
QScrollArea#leftSidebar, QScrollArea#adsbSidebar {
    background-color: #18191D;
    border: none;
    border-right: 1px solid #2A2C34;
}
QScrollArea#leftSidebar > QWidget > QWidget, QScrollArea#adsbSidebar > QWidget > QWidget {
    background-color: #18191D;
}
QFrame#modeSwitchBar {
    background-color: #121316;
    border: 1px solid #2C2E36;
    border-radius: 7px;
}
QPushButton#modeTabBtn {
    background-color: transparent;
    border: none;
    border-radius: 5px;
    padding: 4px 12px;
    color: #8E8E93;
    font-weight: 500;
    font-size: 12px;
}
QPushButton#modeTabBtn:hover:!checked {
    color: #E5E5EA;
    background-color: rgba(255, 255, 255, 0.04);
}
QPushButton#modeTabBtn:checked {
    background-color: #31333C;
    color: #F5F5F7;
    font-weight: 600;
}
QFrame#sectionCard {
    background-color: #202126;
    border: 1px solid #2C2E36;
    border-radius: 8px;
}
QPushButton#sectionHeader {
    background-color: transparent;
    border: none;
    border-radius: 8px;
    padding: 0 10px;
    text-align: left;
    font-weight: 600;
    color: #D1D1D6;
    font-size: 12px;
}
QPushButton#sectionHeader:hover {
    background-color: rgba(255, 255, 255, 0.035);
    color: #F5F5F7;
}
QWidget#sectionBody {
    background-color: transparent;
}
QPushButton {
    background-color: #2B2D35;
    border: 1px solid #3A3D47;
    border-radius: 6px;
    padding: 4px 10px;
    color: #E5E5EA;
}
QPushButton:hover {
    background-color: #353842;
    border-color: #4A4E5B;
}
QPushButton:pressed {
    background-color: #25272E;
}
QPushButton:checked {
    background-color: #0A84FF;
    border-color: #0A84FF;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton:disabled {
    background-color: #22242A;
    border-color: #2B2D35;
    color: #5C5E66;
}
QPushButton#ghostBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 0;
}
QPushButton#ghostBtn:hover {
    background-color: #2A2C34;
    border-color: #383B45;
}
QPushButton#ghostBtn:checked {
    background-color: #2D303A;
    border-color: #3E424F;
}
QPushButton#startBtn {
    background-color: #28A745;
    border: 1px solid #2FB950;
    color: #FFFFFF;
    font-weight: 600;
    font-size: 12px;
    padding: 0 14px;
    border-radius: 6px;
}
QPushButton#startBtn:hover {
    background-color: #2FBE52;
    border-color: #34C759;
}
QPushButton#startBtn:checked {
    background-color: #D93830;
    border-color: #FF453A;
}
QPushButton#startBtn:checked:hover {
    background-color: #E5433B;
}
QPushButton#recBtn:checked {
    background-color: rgba(255, 69, 58, 0.20);
    border-color: #FF453A;
    color: #FF6961;
    font-weight: 600;
}
QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit {
    background-color: #141519;
    border: 1px solid #2E3038;
    border-radius: 6px;
    padding: 3px 8px;
    color: #F2F2F7;
    min-height: 20px;
}
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border-color: #0A84FF;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox::down-arrow {
    image: none;
    width: 0;
    height: 0;
}
QComboBox QAbstractItemView {
    background-color: #22242C;
    border: 1px solid #3C3F4B;
    border-radius: 7px;
    color: #F2F2F7;
    selection-background-color: #0A84FF;
    selection-color: #FFFFFF;
    outline: none;
    padding: 4px;
}
QComboBox QAbstractItemView::item {
    min-height: 24px;
    padding: 2px 8px;
    border-radius: 4px;
}
QComboBox QAbstractItemView::item:hover {
    background-color: rgba(255, 255, 255, 0.07);
}
QComboBox QAbstractItemView::item:selected {
    background-color: #0A84FF;
    color: #FFFFFF;
}
QCheckBox {
    spacing: 6px;
    color: #D1D1D6;
    background: transparent;
}
QLabel {
    background: transparent;
}
QTableWidget {
    background-color: #141519;
    alternate-background-color: #191B20;
    gridline-color: transparent;
    border: 1px solid #2A2C34;
    border-radius: 6px;
    selection-background-color: rgba(10, 132, 255, 0.28);
    selection-color: #FFFFFF;
    font-size: 11px;
    outline: none;
}
QTableWidget::item {
    padding: 2px 5px;
    border: none;
}
QHeaderView::section {
    background-color: #1C1E23;
    color: #8E8E93;
    border: none;
    border-bottom: 1px solid #2A2C34;
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 600;
}
QSlider::groove:horizontal {
    height: 3px;
    background: #353740;
    border-radius: 1.5px;
}
QSlider::sub-page:horizontal {
    background: #0A84FF;
    border-radius: 1.5px;
}
QSlider::handle:horizontal {
    background: #EBEBF0;
    border: 1px solid #1C1D21;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}
QSlider::groove:vertical {
    width: 3px;
    background: #353740;
    border-radius: 1.5px;
}
QSlider::handle:vertical {
    background: #EBEBF0;
    border: 1px solid #1C1D21;
    width: 12px;
    height: 12px;
    margin: 0 -5px;
    border-radius: 6px;
}
QSlider::handle:vertical:hover {
    background: #FFFFFF;
}
QSlider::sub-page:vertical {
    background: #353740;
    border-radius: 1.5px;
}
QSlider::add-page:vertical {
    background: #0A84FF;
    border-radius: 1.5px;
}
QProgressBar {
    background-color: #141519;
    border: 1px solid #2E3038;
    border-radius: 6px;
    text-align: center;
    color: #E5E5EA;
    font-weight: 500;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: rgba(10, 132, 255, 0.55);
    border-radius: 5px;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px 1px;
}
QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 0.16);
    min-height: 28px;
    border-radius: 3px;
}
QScrollBar::handle:vertical:hover {
    background: rgba(255, 255, 255, 0.30);
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0;
    background: transparent;
}
QScrollBar:horizontal {
    background: transparent;
    height: 6px;
    margin: 1px 2px;
}
QScrollBar::handle:horizontal {
    background: rgba(255, 255, 255, 0.16);
    min-width: 28px;
    border-radius: 3px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0;
    background: transparent;
}
QSplitter::handle {
    background-color: #141518;
}
QStatusBar {
    background-color: #18191D;
    border-top: 1px solid #2A2C34;
    color: #8E8E93;
    font-size: 11px;
}
QStatusBar::item {
    border: none;
}
QTabWidget::pane {
    border: none;
    background: #141518;
}
QTabBar::tab {
    background: transparent;
    color: #8E8E93;
    border: 1px solid transparent;
    padding: 5px 12px;
    margin-right: 4px;
    margin-bottom: 4px;
    border-radius: 6px;
    font-weight: 500;
    font-size: 12px;
}
QTabBar::tab:selected {
    background: #272932;
    color: #F5F5F7;
    border-color: #363945;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background: rgba(255, 255, 255, 0.04);
    color: #D1D1D6;
}
"""

# Waterfall colormap presets
WF_COLORMAPS = {
    "CLASSIC": (
        "Classic",
        np.array([0.0, 0.22, 0.48, 0.74, 1.0]),
        np.array([
            [10, 12, 22, 255],
            [20, 48, 118, 255],
            [42, 162, 228, 255],
            [245, 168, 42, 255],
            [255, 250, 192, 255],
        ], dtype=np.ubyte),
    ),
    "VIRIDIS": (
        "Viridis",
        np.array([0.0, 0.25, 0.50, 0.75, 1.0]),
        np.array([
            [18, 14, 38, 255],
            [59, 82, 139, 255],
            [33, 145, 140, 255],
            [94, 201, 98, 255],
            [253, 231, 37, 255],
        ], dtype=np.ubyte),
    ),
    "INFERNO": (
        "Inferno",
        np.array([0.0, 0.22, 0.48, 0.75, 1.0]),
        np.array([
            [10, 10, 18, 255],
            [84, 18, 110, 255],
            [187, 55, 84, 255],
            [249, 140, 16, 255],
            [252, 252, 174, 255],
        ], dtype=np.ubyte),
    ),
    "GQRX": (
        "GQRX",
        np.array([0.0, 0.25, 0.50, 0.75, 1.0]),
        np.array([
            [8, 10, 22, 255],
            [14, 72, 195, 255],
            [30, 196, 130, 255],
            [240, 200, 28, 255],
            [255, 69, 58, 255],
        ], dtype=np.ubyte),
    ),
    "GREY": (
        "Monochrome",
        np.array([0.0, 0.35, 0.70, 1.0]),
        np.array([
            [10, 12, 16, 255],
            [85, 90, 98, 255],
            [185, 190, 198, 255],
            [248, 250, 252, 255],
        ], dtype=np.ubyte),
    ),
}
WF_POS = WF_COLORMAPS["CLASSIC"][1]
WF_COLORS = WF_COLORMAPS["CLASSIC"][2]

# Inferno thermal colormap for 2D Active-Frequency Heatmap
HM_POS = np.array([0.0, 0.18, 0.44, 0.72, 1.0])
HM_COLORS = np.array([
    [8, 10, 18, 255],
    [76, 18, 114, 255],
    [192, 48, 84, 255],
    [248, 134, 30, 255],
    [255, 248, 164, 255],
], dtype=np.ubyte)


def _heat_qcolor(norm_0_1: float) -> QtGui.QColor:
    """Interpolate a smooth Inferno heat QColor for norm in [0, 1]."""
    v = float(max(0.0, min(1.0, norm_0_1)))
    r = int(np.interp(v, HM_POS, HM_COLORS[:, 0]))
    g = int(np.interp(v, HM_POS, HM_COLORS[:, 1]))
    b = int(np.interp(v, HM_POS, HM_COLORS[:, 2]))
    return QtGui.QColor(r, g, b)


class _SidebarWheelBlocker(QtCore.QObject):
    """Disables mouse-wheel option/value changes on sidebar controls and forwards scrolling to the sidebar."""

    def __init__(self, scroll_area: QtWidgets.QScrollArea, parent=None):
        super().__init__(parent or scroll_area)
        self._scroll_area = scroll_area

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Wheel:
            vbar = self._scroll_area.verticalScrollBar()
            if vbar is not None and vbar.isVisible():
                delta = event.angleDelta().y()
                if delta == 0:
                    delta = event.pixelDelta().y()
                if delta != 0:
                    step = max(1, int(round((delta / 120.0) * vbar.singleStep() * 3)))
                    if delta < 0:
                        step = -abs(step)
                    else:
                        step = abs(step)
                    vbar.setValue(vbar.value() - step)
            event.accept()
            return True
        return False


class _WaterfallScaleWidget(QtWidgets.QFrame):
    """Compact vertical waterfall color scale aligned with the spectrum Y-range slider strip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(72)
        self.setStyleSheet("QFrame { background: #1C1D21; border: 1px solid #2A2C34; border-radius: 8px; }")
        self._lo_db = -67.0
        self._hi_db = -39.0
        self._cmap_pos = WF_POS
        self._cmap_colors = WF_COLORS
        mono_css = f"font-family: '{pick_mono_family()}', monospace;"

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.setSpacing(4)

        lbl_t = QtWidgets.QLabel("色阶")
        lbl_t.setAlignment(QtCore.Qt.AlignCenter)
        lbl_t.setStyleSheet("border: none; color: #8E8E93; font-size: 10px; font-weight: 500;")
        lay.addWidget(lbl_t)

        self._lbl_hi = QtWidgets.QLabel("-39")
        self._lbl_hi.setAlignment(QtCore.Qt.AlignCenter)
        self._lbl_hi.setStyleSheet(f"border: none; color: #F5E6A3; {mono_css} font-size: 10px;")
        lay.addWidget(self._lbl_hi)

        self._bar = QtWidgets.QWidget()
        self._bar.setMinimumHeight(40)
        self._bar.setStyleSheet("border: none; background: transparent;")
        self._bar.paintEvent = self._paint_bar
        lay.addWidget(self._bar, 1)

        self._lbl_lo = QtWidgets.QLabel("-67")
        self._lbl_lo.setAlignment(QtCore.Qt.AlignCenter)
        self._lbl_lo.setStyleSheet(f"border: none; color: #7CC4FA; {mono_css} font-size: 10px;")
        lay.addWidget(self._lbl_lo)

    def set_levels(self, lo_db: float, hi_db: float):
        if abs(lo_db - self._lo_db) < 0.4 and abs(hi_db - self._hi_db) < 0.4:
            return
        self._lo_db = float(lo_db)
        self._hi_db = float(hi_db)
        self._lbl_hi.setText(f"{self._hi_db:.0f}")
        self._lbl_lo.setText(f"{self._lo_db:.0f}")

    def set_colormap(self, pos: np.ndarray, colors: np.ndarray):
        self._cmap_pos = pos
        self._cmap_colors = colors
        self._bar.update()

    def _paint_bar(self, _ev):
        p = QtGui.QPainter(self._bar)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        w, h = self._bar.width(), self._bar.height()
        bw = 10
        bx = max(4, (w - bw) // 2)
        rect = QtCore.QRectF(bx, 2, bw, max(2, h - 4))
        grad = QtGui.QLinearGradient(0, rect.bottom(), 0, rect.top())
        for pos, col in zip(self._cmap_pos, self._cmap_colors):
            grad.setColorAt(float(pos), QtGui.QColor(int(col[0]), int(col[1]), int(col[2])))
        p.setPen(QtGui.QPen(QtGui.QColor("#363944"), 0.8))
        p.setBrush(grad)
        p.drawRoundedRect(rect, 4.0, 4.0)
        p.end()


class _ThermalLegendBar(QtWidgets.QWidget):
    """Minimal horizontal Inferno gradient bar for the 2D activity heatmap footer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(116, 10)

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = QtCore.QRectF(0.5, 1.5, self.width() - 1.0, self.height() - 3.0)
        grad = QtGui.QLinearGradient(rect.left(), 0, rect.right(), 0)
        for pos, col in zip(HM_POS, HM_COLORS):
            grad.setColorAt(float(pos), QtGui.QColor(int(col[0]), int(col[1]), int(col[2])))
        p.setPen(QtGui.QPen(QtGui.QColor("#363944"), 0.8))
        p.setBrush(grad)
        p.drawRoundedRect(rect, 3.0, 3.0)
        p.end()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings_path: Path | None = None):
        super().__init__()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            if not isinstance(app.style(), MacDarkProxyStyle):
                base = QtWidgets.QStyleFactory.create("Fusion")
                if base is not None:
                    app.setStyle(MacDarkProxyStyle(base))
            apply_macos_dark_palette(app)
        self.setWindowTitle("OmniSDR")
        self.resize(1420, 880)
        self.setStyleSheet(MACOS_DARK_QSS)
        self._mono_family = pick_mono_family()
        self._mono_css = f"font-family: '{self._mono_family}', 'Consolas', monospace;"
        self._rate_values = list(SUPPORTED_RATES.keys())
        self._applied_rate_idx = self._rate_values.index(1_152_000) if 1_152_000 in self._rate_values else 0

        self.engine = OmniSdrEngine()
        self._wf_rows = 220
        self._wf_max_cols = 1024
        self._wf_cols = 1024
        self._wf_img = np.full((self._wf_rows, self._wf_cols), -85.0, dtype=np.float32)
        self._wf_u8 = np.zeros((self._wf_rows, self._wf_cols), dtype=np.uint8)
        self._last_wf_draw_t = 0.0
        self._last_wf_seq = -1
        self._updating_ui = False
        self._loading_settings = False
        self._settings_path = Path(settings_path) if settings_path is not None else SETTINGS_PATH
        self._spec_min_db = -88
        self._spec_max_db = -14
        self._last_floor_db = -65.0
        self._wf_offset_db = -2.0
        self._wf_range_db = 28.0
        self._show_bandplan = True
        self._show_bookmarks = True
        self._max_hold_enabled = False
        self._fft_smooth_alpha = 0.25  # 0.0=raw, up to 0.85=silky smooth
        self._snap_hz = -1  # -1=Auto by mode, 0=Off, or exact Hz
        self._wf_cmap_key = "CLASSIC"
        self._psd_smooth: np.ndarray | None = None
        self._psd_max_hold: np.ndarray | None = None
        self._last_spec_span_key = None
        self._iq_file_path: Path | None = None
        self._iq_seeking = False
        self._band_items: list[tuple[QtWidgets.QGraphicsRectItem, pg.TextItem]] = []
        self._bookmark_items: list[tuple[pg.InfiniteLine, pg.TextItem]] = []
        self._last_bp_key = None
        self._last_mode_for_bw = None
        self._last_hm_ui_t = 0.0
        self._last_adsb_ui_t = 0.0
        self._adsb_selected_icao = ""
        self._adsb_last_rows: dict[str, dict] = {}
        self._app_mode = "RADIO"  # "RADIO" | "ADSB"
        self._saved_radio_vfo_hz = 438_475_000
        self._saved_radio_sr = 1_152_000
        self._saved_radio_muted = False
        self._saved_radio_gain = 32.8
        self._saved_radio_agc = False
        self._last_peaks_ui_t = 0.0
        self._last_rec_badge: bool | None = None
        self._updating_rec_checks = False
        self._updating_fav_checks = False
        self._last_fav_star_state: bool | None = None
        self._wheel_filters: list[_SidebarWheelBlocker] = []
        self._hm_label_items: list[pg.TextItem] = []
        self._hm_last_freqs = np.zeros(0, dtype=np.float64)
        self._hm_last_span = (438.0, 440.0)

        self._save_settings_timer = QtCore.QTimer(self)
        self._save_settings_timer.setSingleShot(True)
        self._save_settings_timer.timeout.connect(self._save_settings_now)

        self._build_ui()
        self._load_and_apply_settings()
        self._connect_settings_autosave()

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(35)  # ~28-30 FPS smooth display

    def _make_vsep(self) -> QtWidgets.QFrame:
        sep = QtWidgets.QFrame()
        sep.setObjectName("toolbarSep")
        sep.setFixedSize(1, 22)
        return sep

    def _set_start_btn_running(self, running: bool):
        self.start_btn.setChecked(running)
        if running:
            self.start_btn.setIcon(make_icon("stop", "#FFFFFF", 12))
            self.start_btn.setText("停止")
        else:
            self.start_btn.setIcon(make_icon("play", "#FFFFFF", 12))
            self.start_btn.setText("启动")

    def _style_table(self, tbl: QtWidgets.QTableWidget):
        tbl.verticalHeader().setVisible(False)
        tbl.verticalHeader().setDefaultSectionSize(24)
        tbl.setShowGrid(False)
        tbl.setFont(make_mono_font(9))
        tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        tbl.setAlternatingRowColors(True)

    def _style_plot_axes(self, plot: pg.PlotWidget):
        tick_font = make_mono_font(8)
        axis_pen = pg.mkPen("#2B2D36", width=1)
        text_pen = pg.mkPen("#7C7F89")
        label_style = {"color": "#7C7F89", "font-size": "10px"}
        for side in ("left", "bottom"):
            ax = plot.getAxis(side)
            ax.setPen(axis_pen)
            ax.setTextPen(text_pen)
            ax.setTickFont(tick_font)
            if ax.labelText:
                plot.setLabel(side, ax.labelText, units=ax.labelUnits or None, **label_style)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # =====================================================================
        # 1. TOP UNIFIED TOOLBAR (macOS Toolbar Proportions)
        # =====================================================================
        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("topBar")
        top_bar.setFixedHeight(58)
        tb = QtWidgets.QHBoxLayout(top_bar)
        tb.setContentsMargins(12, 7, 14, 7)
        tb.setSpacing(10)

        self.menu_btn = QtWidgets.QPushButton()
        self.menu_btn.setObjectName("ghostBtn")
        self.menu_btn.setCheckable(True)
        self.menu_btn.setChecked(True)
        self.menu_btn.setFixedSize(32, 32)
        self.menu_btn.setIcon(make_icon("sidebar", "#D1D1D6", 16))
        self.menu_btn.setIconSize(QtCore.QSize(16, 16))
        self.menu_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.menu_btn.setToolTip("显示或隐藏侧边栏")
        self.menu_btn.clicked.connect(lambda c: self.left_stack.setVisible(c))
        tb.addWidget(self.menu_btn)

        self.start_btn = QtWidgets.QPushButton("启动")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setCheckable(True)
        self.start_btn.setFixedHeight(32)
        self.start_btn.setMinimumWidth(78)
        self.start_btn.setIcon(make_icon("play", "#FFFFFF", 12))
        self.start_btn.setIconSize(QtCore.QSize(12, 12))
        self.start_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.start_btn.clicked.connect(self._on_toggle_start)
        tb.addWidget(self.start_btn)

        tb.addWidget(self._make_vsep())

        # macOS-style segmented mode switcher
        mode_switch_frame = QtWidgets.QFrame()
        mode_switch_frame.setObjectName("modeSwitchBar")
        mode_switch_frame.setFixedHeight(32)
        msl = QtWidgets.QHBoxLayout(mode_switch_frame)
        msl.setContentsMargins(2, 2, 2, 2)
        msl.setSpacing(2)
        self.app_mode_group = QtWidgets.QButtonGroup(self)
        self.app_mode_group.setExclusive(True)

        self.btn_mode_radio = QtWidgets.QPushButton("无线电")
        self.btn_mode_radio.setObjectName("modeTabBtn")
        self.btn_mode_radio.setCheckable(True)
        self.btn_mode_radio.setChecked(True)
        self.btn_mode_radio.setIcon(make_icon("radio", "#D1D1D6", 13))
        self.btn_mode_radio.setIconSize(QtCore.QSize(13, 13))
        self.btn_mode_radio.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn_mode_radio.clicked.connect(lambda: self._switch_app_mode("RADIO"))
        self.app_mode_group.addButton(self.btn_mode_radio)
        msl.addWidget(self.btn_mode_radio)

        self.btn_mode_adsb = QtWidgets.QPushButton("ADS-B")
        self.btn_mode_adsb.setObjectName("modeTabBtn")
        self.btn_mode_adsb.setCheckable(True)
        self.btn_mode_adsb.setIcon(make_icon("plane", "#D1D1D6", 13))
        self.btn_mode_adsb.setIconSize(QtCore.QSize(13, 13))
        self.btn_mode_adsb.setCursor(QtCore.Qt.PointingHandCursor)
        self.btn_mode_adsb.clicked.connect(lambda: self._switch_app_mode("ADSB"))
        self.app_mode_group.addButton(self.btn_mode_adsb)
        msl.addWidget(self.btn_mode_adsb)
        tb.addWidget(mode_switch_frame)

        tb.addWidget(self._make_vsep())

        # Mode-specific right side of top header bar
        self.top_stack = QtWidgets.QStackedWidget()
        self.top_stack.setStyleSheet("QStackedWidget { background: transparent; }")

        # --- Top Bar Page 0: General Radio Controls ---
        top_radio = QtWidgets.QWidget()
        top_radio.setObjectName("topRadio")
        top_radio.setStyleSheet("QWidget#topRadio { background: transparent; }")
        tr_l = QtWidgets.QHBoxLayout(top_radio)
        tr_l.setContentsMargins(0, 0, 0, 0)
        tr_l.setSpacing(8)

        self.freq_widget = FrequencyDisplayWidget(initial_hz=438_475_000)
        self.freq_widget.frequencyChanged.connect(self._on_freq_widget_changed)
        tr_l.addWidget(self.freq_widget)

        self.top_fav_btn = QtWidgets.QPushButton()
        self.top_fav_btn.setObjectName("ghostBtn")
        self.top_fav_btn.setFixedSize(30, 30)
        self.top_fav_btn.setIcon(make_icon("star", "#8E8E93", 15))
        self.top_fav_btn.setIconSize(QtCore.QSize(15, 15))
        self.top_fav_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.top_fav_btn.setToolTip("收藏或取消收藏当前频率")
        self.top_fav_btn.clicked.connect(self._on_top_fav_clicked)
        tr_l.addWidget(self.top_fav_btn)

        tr_l.addWidget(self._make_vsep())

        self.mute_btn = QtWidgets.QPushButton()
        self.mute_btn.setObjectName("ghostBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedSize(30, 30)
        self.mute_btn.setIcon(make_icon("volume", "#D1D1D6", 15))
        self.mute_btn.setIconSize(QtCore.QSize(15, 15))
        self.mute_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.mute_btn.setToolTip("静音")
        self.mute_btn.clicked.connect(self._on_toggle_mute)
        tr_l.addWidget(self.mute_btn)

        self.vol_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.vol_slider.setRange(0, 120)
        self.vol_slider.setValue(75)
        self.vol_slider.setFixedWidth(84)
        self.vol_slider.setToolTip("输出音量")
        self.vol_slider.valueChanged.connect(lambda v: self.engine.set_volume(v / 100.0))
        tr_l.addWidget(self.vol_slider)

        tr_l.addStretch(1)

        self.snr_bar = QtWidgets.QProgressBar()
        self.snr_bar.setRange(0, 35)
        self.snr_bar.setValue(0)
        self.snr_bar.setFormat("SNR +0.0 dB · 静噪关")
        self.snr_bar.setFixedSize(178, 24)
        self.snr_bar.setFont(make_mono_font(9))
        tr_l.addWidget(self.snr_bar)

        self.lbl_mode_badge = QtWidgets.QLabel("NFM · AUTO")
        self.lbl_mode_badge.setStyleSheet(
            f"{self._mono_css} font-size: 11px; font-weight: 600; color: #5AC8FA; "
            "padding: 4px 10px; background: #141519; border: 1px solid #2E3038; border-radius: 6px;"
        )
        tr_l.addWidget(self.lbl_mode_badge)

        self.lbl_rec_badge = QtWidgets.QLabel("REC")
        self.lbl_rec_badge.setStyleSheet(
            f"{self._mono_css} font-size: 11px; font-weight: 600; color: #5C5E66; "
            "padding: 4px 9px; background: #141519; border: 1px solid #2A2C34; border-radius: 6px;"
        )
        tr_l.addWidget(self.lbl_rec_badge)
        self.top_stack.addWidget(top_radio)

        # --- Top Bar Page 1: 1090 MHz ADS-B Radar HUD ---
        top_adsb = QtWidgets.QWidget()
        top_adsb.setObjectName("topAdsb")
        top_adsb.setStyleSheet("QWidget#topAdsb { background: transparent; }")
        ta_l = QtWidgets.QHBoxLayout(top_adsb)
        ta_l.setContentsMargins(0, 0, 0, 0)
        ta_l.setSpacing(10)

        lbl_adsb_freq_pill = QtWidgets.QLabel("1090.000 MHz · 2.400 MS/s")
        lbl_adsb_freq_pill.setStyleSheet(
            f"{self._mono_css} font-size: 13px; font-weight: 600; color: #F5F5F7; "
            "padding: 5px 12px; background: #141519; border: 1px solid #2E3038; border-radius: 6px;"
        )
        ta_l.addWidget(lbl_adsb_freq_pill)

        self.lbl_adsb_summary = QtWidgets.QLabel("未启动")
        self.lbl_adsb_summary.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 11px;")
        ta_l.addWidget(self.lbl_adsb_summary, 1)

        self.lbl_adsb_range_badge = QtWidgets.QLabel("MAX -- km")
        self.lbl_adsb_range_badge.setStyleSheet(
            f"{self._mono_css} font-size: 11px; font-weight: 600; color: #BF9EFF; "
            "padding: 4px 10px; background: #141519; border: 1px solid #2E3038; border-radius: 6px;"
        )
        ta_l.addWidget(self.lbl_adsb_range_badge)

        self.lbl_adsb_status_badge = QtWidgets.QLabel("未启动")
        self.lbl_adsb_status_badge.setStyleSheet(
            "font-size: 11px; font-weight: 600; color: #8E8E93; "
            "padding: 4px 10px; background: #141519; border: 1px solid #2E3038; border-radius: 6px;"
        )
        ta_l.addWidget(self.lbl_adsb_status_badge)
        self.top_stack.addWidget(top_adsb)

        tb.addWidget(self.top_stack, 1)
        outer.addWidget(top_bar)

        # =====================================================================
        # 2. MAIN HORIZONTAL BODY: LEFT INSPECTOR SIDEBAR + RIGHT WORKSPACE
        # =====================================================================
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setHandleWidth(4)

        # --- LEFT SIDEBAR (macOS Inspector Cards) ---
        self.left_sidebar = QtWidgets.QScrollArea()
        self.left_sidebar.setObjectName("leftSidebar")
        self.left_sidebar.setWidgetResizable(True)
        self.left_sidebar.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.left_sidebar.setMinimumWidth(320)
        self.left_sidebar.setMaximumWidth(420)

        sb_container = QtWidgets.QWidget()
        sb = QtWidgets.QVBoxLayout(sb_container)
        sb.setContentsMargins(10, 10, 10, 12)
        sb.setSpacing(10)

        # === Module 1: Source ===
        sec_src = CollapsibleSection("信号源", expanded=True)
        src_form = QtWidgets.QGridLayout()
        src_form.setHorizontalSpacing(8)
        src_form.setVerticalSpacing(8)
        src_form.setColumnStretch(1, 1)

        src_form.addWidget(QtWidgets.QLabel("来源"), 0, 0)
        self.src_type_combo = QtWidgets.QComboBox()
        self.src_type_combo.setMinimumWidth(0)
        self.src_type_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.src_type_combo.addItem("RTL-SDR", "RTLSDR")
        self.src_type_combo.addItem("IQ 文件", "FILE")
        self.src_type_combo.currentIndexChanged.connect(self._on_source_type_changed)
        src_form.addWidget(self.src_type_combo, 0, 1, 1, 2)

        # RTL-SDR hardware parameters sub-widget
        self.rtlsdr_src_box = QtWidgets.QWidget()
        self.rtlsdr_src_box.setStyleSheet("background: transparent;")
        rtl_g = QtWidgets.QGridLayout(self.rtlsdr_src_box)
        rtl_g.setContentsMargins(0, 0, 0, 0)
        rtl_g.setHorizontalSpacing(8)
        rtl_g.setVerticalSpacing(8)
        rtl_g.setColumnStretch(1, 1)

        rtl_g.addWidget(QtWidgets.QLabel("采样率"), 0, 0)
        self.rate_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.rate_slider.setRange(0, len(self._rate_values) - 1)
        self.rate_slider.setPageStep(1)
        self.rate_slider.setValue(self._applied_rate_idx)
        self.rate_slider.setToolTip("拖动调整采样带宽（240 kS/s – 3.072 MS/s）")
        self.rate_slider.valueChanged.connect(self._on_rate_slider_changed)
        self.rate_slider.sliderReleased.connect(self._on_rate_slider_released)
        rtl_g.addWidget(self.rate_slider, 0, 1)
        self.rate_lbl = QtWidgets.QLabel(SUPPORTED_RATES[self._rate_values[self._applied_rate_idx]]["label"])
        self.rate_lbl.setFixedWidth(74)
        self.rate_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.rate_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        rtl_g.addWidget(self.rate_lbl, 0, 2)

        rtl_g.addWidget(QtWidgets.QLabel("增益"), 1, 0)
        self.gain_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gain_slider.setRange(0, 496)
        self.gain_slider.setValue(328)
        self.gain_slider.valueChanged.connect(self._on_gain_changed)
        rtl_g.addWidget(self.gain_slider, 1, 1)
        self.gain_lbl = QtWidgets.QLabel("32.8 dB")
        self.gain_lbl.setFixedWidth(74)
        self.gain_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.gain_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        rtl_g.addWidget(self.gain_lbl, 1, 2)

        agc_ppm_row = QtWidgets.QHBoxLayout()
        agc_ppm_row.setSpacing(8)
        self.agc_chk = QtWidgets.QCheckBox("AGC")
        self.agc_chk.stateChanged.connect(self._on_gain_changed)
        agc_ppm_row.addWidget(self.agc_chk)
        agc_ppm_row.addStretch(1)
        agc_ppm_row.addWidget(QtWidgets.QLabel("PPM"))
        self.ppm_spin = QtWidgets.QSpinBox()
        self.ppm_spin.setFont(make_mono_font(9))
        self.ppm_spin.setRange(-200, 200)
        self.ppm_spin.setValue(14)
        self.ppm_spin.setFixedWidth(64)
        self.ppm_spin.valueChanged.connect(self._on_radio_ppm_changed)
        agc_ppm_row.addWidget(self.ppm_spin)
        rtl_g.addLayout(agc_ppm_row, 2, 0, 1, 3)
        src_form.addWidget(self.rtlsdr_src_box, 1, 0, 1, 3)

        # Offline IQ File Playback sub-widget (shown when source == FILE)
        self.iq_file_box = QtWidgets.QFrame()
        self.iq_file_box.setStyleSheet("QFrame { background: #141519; border: 1px solid #2A2C34; border-radius: 6px; }")
        self.iq_file_box.setVisible(False)
        iqf_l = QtWidgets.QVBoxLayout(self.iq_file_box)
        iqf_l.setContentsMargins(8, 8, 8, 8)
        iqf_l.setSpacing(6)

        iqf_r1 = QtWidgets.QHBoxLayout()
        iqf_r1.setSpacing(6)
        self.btn_iq_pick = QtWidgets.QPushButton("打开文件")
        self.btn_iq_pick.setIcon(make_icon("folder", "#D1D1D6", 13))
        self.btn_iq_pick.setIconSize(QtCore.QSize(13, 13))
        self.btn_iq_pick.setFixedHeight(26)
        self.btn_iq_pick.clicked.connect(self._on_pick_iq_file)
        self.chk_iq_loop = QtWidgets.QCheckBox("循环")
        self.chk_iq_loop.setChecked(True)
        self.chk_iq_loop.stateChanged.connect(lambda st: setattr(self.engine.iq_file, "loop", st == QtCore.Qt.Checked))
        self.btn_iq_pause = QtWidgets.QPushButton()
        self.btn_iq_pause.setCheckable(True)
        self.btn_iq_pause.setFixedSize(28, 26)
        self.btn_iq_pause.setIcon(make_icon("pause", "#D1D1D6", 12))
        self.btn_iq_pause.setIconSize(QtCore.QSize(12, 12))
        self.btn_iq_pause.setToolTip("暂停 / 继续")
        self.btn_iq_pause.clicked.connect(self._on_iq_pause_toggled)
        iqf_r1.addWidget(self.btn_iq_pick, 1)
        iqf_r1.addWidget(self.chk_iq_loop)
        iqf_r1.addWidget(self.btn_iq_pause)
        iqf_l.addLayout(iqf_r1)

        self.lbl_iq_file_info = QtWidgets.QLabel("未选择文件 (.cu8 / .cf32)")
        self.lbl_iq_file_info.setWordWrap(True)
        self.lbl_iq_file_info.setStyleSheet(f"border: none; color: #8E8E93; {self._mono_css} font-size: 11px;")
        iqf_l.addWidget(self.lbl_iq_file_info)

        iqf_r2 = QtWidgets.QHBoxLayout()
        iqf_r2.setSpacing(6)
        self.iq_seek_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.iq_seek_slider.setRange(0, 1000)
        self.iq_seek_slider.setValue(0)
        self.iq_seek_slider.sliderPressed.connect(lambda: setattr(self, "_iq_seeking", True))
        self.iq_seek_slider.sliderReleased.connect(self._on_iq_seek_released)
        self.lbl_iq_time = QtWidgets.QLabel("00:00 / 00:00")
        self.lbl_iq_time.setStyleSheet(f"border: none; color: #5AC8FA; {self._mono_css} font-size: 10px;")
        iqf_r2.addWidget(self.iq_seek_slider, 1)
        iqf_r2.addWidget(self.lbl_iq_time)
        iqf_l.addLayout(iqf_r2)
        src_form.addWidget(self.iq_file_box, 2, 0, 1, 3)

        # Audio Output Device Selector
        src_form.addWidget(QtWidgets.QLabel("输出"), 3, 0)
        self.audio_dev_combo = QtWidgets.QComboBox()
        self.audio_dev_combo.setMinimumWidth(0)
        self.audio_dev_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for dev_id, dev_name in list_audio_output_devices():
            self.audio_dev_combo.addItem(dev_name, dev_id)
        self.audio_dev_combo.currentIndexChanged.connect(self._on_audio_dev_changed)
        src_form.addWidget(self.audio_dev_combo, 3, 1, 1, 2)

        sec_src.add_layout(src_form)
        sb.addWidget(sec_src)

        # === Module 2: Radio & Demodulator ===
        sec_radio = CollapsibleSection("解调与滤波", expanded=True)
        mode_grid = QtWidgets.QGridLayout()
        mode_grid.setSpacing(5)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_btns: dict[str, QtWidgets.QPushButton] = {}
        modes = ["AUTO", "WFM", "NFM", "AM", "USB", "LSB", "CW", "DMR"]
        for idx, m in enumerate(modes):
            b = QtWidgets.QPushButton(m)
            b.setCheckable(True)
            b.setFixedHeight(26)
            b.setFont(make_mono_font(9, bold=True))
            if m == "AUTO":
                b.setChecked(True)
            b.clicked.connect(lambda checked, mode=m: self._on_mode_clicked(mode))
            self.mode_group.addButton(b)
            self.mode_btns[m] = b
            mode_grid.addWidget(b, idx // 4, idx % 4)
        sec_radio.add_layout(mode_grid)

        rad_form = QtWidgets.QGridLayout()
        rad_form.setHorizontalSpacing(8)
        rad_form.setVerticalSpacing(8)
        rad_form.setColumnStretch(1, 1)
        rad_form.addWidget(QtWidgets.QLabel("带宽"), 0, 0)
        self.bw_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.bw_slider.setRange(50, 800)
        self.bw_slider.setValue(130)
        self.bw_slider.valueChanged.connect(self._on_bw_changed)
        rad_form.addWidget(self.bw_slider, 0, 1)
        self.bw_lbl = QtWidgets.QLabel("13.0 kHz")
        self.bw_lbl.setFixedWidth(58)
        self.bw_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.bw_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        rad_form.addWidget(self.bw_lbl, 0, 2)
        self.bw_reset_btn = QtWidgets.QPushButton("默认")
        self.bw_reset_btn.setFixedSize(42, 22)
        self.bw_reset_btn.setStyleSheet("padding: 0 4px; font-size: 11px;")
        self.bw_reset_btn.setToolTip("恢复当前模式默认带宽")
        self.bw_reset_btn.clicked.connect(self._on_bw_reset)
        rad_form.addWidget(self.bw_reset_btn, 0, 3)

        rad_form.addWidget(QtWidgets.QLabel("静噪"), 1, 0)
        self.sq_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sq_slider.setRange(30, 250)
        self.sq_slider.setValue(85)
        self.sq_slider.valueChanged.connect(self._on_squelch_changed)
        rad_form.addWidget(self.sq_slider, 1, 1)
        self.sq_lbl = QtWidgets.QLabel("+8.5 dB")
        self.sq_lbl.setFixedWidth(58)
        self.sq_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.sq_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        rad_form.addWidget(self.sq_lbl, 1, 2, 1, 2)

        rad_form.addWidget(QtWidgets.QLabel("CW BFO"), 2, 0)
        self.bfo_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.bfo_slider.setRange(400, 1000)
        self.bfo_slider.setValue(700)
        self.bfo_slider.valueChanged.connect(self._on_bfo_changed)
        rad_form.addWidget(self.bfo_slider, 2, 1)
        self.bfo_lbl = QtWidgets.QLabel("700 Hz")
        self.bfo_lbl.setFixedWidth(58)
        self.bfo_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.bfo_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        rad_form.addWidget(self.bfo_lbl, 2, 2, 1, 2)

        # Audio Filters: DNR + De-emphasis + HPF/LPF/IF-NB
        rad_form.addWidget(QtWidgets.QLabel("降噪"), 3, 0)
        dnr_de_row = QtWidgets.QHBoxLayout()
        dnr_de_row.setSpacing(6)
        self.dnr_combo = QtWidgets.QComboBox()
        self.dnr_combo.setMinimumWidth(0)
        self.dnr_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dnr_combo.addItem("关闭", 0)
        self.dnr_combo.addItem("低", 1)
        self.dnr_combo.addItem("中", 2)
        self.dnr_combo.addItem("高", 3)
        self.dnr_combo.currentIndexChanged.connect(self._on_audio_filters_changed)
        dnr_de_row.addWidget(self.dnr_combo, 1)

        dnr_de_row.addWidget(QtWidgets.QLabel("去加重"))
        self.deemp_combo = QtWidgets.QComboBox()
        self.deemp_combo.setFont(make_mono_font(9))
        self.deemp_combo.setMinimumWidth(0)
        self.deemp_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.deemp_combo.addItem("50 µs", "50us")
        self.deemp_combo.addItem("75 µs", "75us")
        self.deemp_combo.addItem("关闭", "OFF")
        self.deemp_combo.currentIndexChanged.connect(self._on_audio_filters_changed)
        dnr_de_row.addWidget(self.deemp_combo, 1)
        rad_form.addLayout(dnr_de_row, 3, 1, 1, 3)

        flt_chk_row = QtWidgets.QHBoxLayout()
        flt_chk_row.setSpacing(10)
        self.chk_audio_hp = QtWidgets.QCheckBox("高通")
        self.chk_audio_hp.setChecked(True)
        self.chk_audio_hp.setToolTip("300 Hz 高通滤波，抑制交流哼声与亚音")
        self.chk_audio_hp.stateChanged.connect(self._on_audio_filters_changed)
        self.chk_audio_lp = QtWidgets.QCheckBox("低通")
        self.chk_audio_lp.setChecked(False)
        self.chk_audio_lp.setToolTip("衰减高频嘶声")
        self.chk_audio_lp.stateChanged.connect(self._on_audio_filters_changed)
        self.chk_if_nb = QtWidgets.QCheckBox("脉冲抑制 NB")
        self.chk_if_nb.setChecked(False)
        self.chk_if_nb.setToolTip("中频脉冲噪声消除")
        self.chk_if_nb.stateChanged.connect(self._on_audio_filters_changed)
        flt_chk_row.addWidget(self.chk_audio_hp)
        flt_chk_row.addWidget(self.chk_audio_lp)
        flt_chk_row.addWidget(self.chk_if_nb)
        flt_chk_row.addStretch(1)
        rad_form.addLayout(flt_chk_row, 4, 0, 1, 4)
        sec_radio.add_layout(rad_form)

        # Compact live decoder telemetry card
        telem_box = QtWidgets.QFrame()
        telem_box.setStyleSheet("QFrame { background: #141519; border: 1px solid #2A2C34; border-radius: 6px; }")
        tl = QtWidgets.QVBoxLayout(telem_box)
        tl.setContentsMargins(9, 8, 9, 8)
        tl.setSpacing(4)
        self.lbl_band_usage = QtWidgets.QLabel(f"波段: {describe_freq_band(438.475)}")
        self.lbl_band_usage.setWordWrap(True)
        self.lbl_band_usage.setStyleSheet("color: #BF9EFF; font-weight: 600; font-size: 11px; border: none;")
        self.lbl_amr_reason = QtWidgets.QLabel("识别: 待机")
        self.lbl_amr_reason.setWordWrap(True)
        self.lbl_amr_reason.setStyleSheet("color: #8E8E93; font-size: 11px; border: none;")
        self.lbl_proto_detail = QtWidgets.QLabel("解码: -")
        self.lbl_proto_detail.setTextFormat(QtCore.Qt.RichText)
        self.lbl_proto_detail.setWordWrap(True)
        self.lbl_proto_detail.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Minimum)
        self.lbl_proto_detail.setStyleSheet("color: #5AC8FA; font-size: 11px; border: none;")
        tl.addWidget(self.lbl_band_usage)
        tl.addWidget(self.lbl_amr_reason)
        tl.addWidget(self.lbl_proto_detail)
        sec_radio.add_widget(telem_box)
        sb.addWidget(sec_radio)

        # === Module 3: Scanner & Channels ===
        sec_scan = CollapsibleSection("扫频与频道", expanded=True)
        sc_row1 = QtWidgets.QHBoxLayout()
        sc_row1.setSpacing(6)
        self.scan_combo = QtWidgets.QComboBox()
        self.scan_combo.setMinimumWidth(0)
        self.scan_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.scan_combo.addItem("关闭", "OFF")
        self.scan_combo.addItem("带内巡航", "INBAND")
        self.scan_combo.addItem("区间扫描", "RANGE")
        self.scan_combo.addItem("收藏轮询", "FAVORITES")
        self.scan_combo.currentIndexChanged.connect(self._on_scan_mode_changed)
        sc_row1.addWidget(self.scan_combo, 1)

        self.skip_btn = QtWidgets.QPushButton("跳过")
        self.skip_btn.setIcon(make_icon("skip", "#D1D1D6", 12))
        self.skip_btn.setIconSize(QtCore.QSize(12, 12))
        self.skip_btn.setFixedHeight(26)
        self.skip_btn.clicked.connect(lambda: self.engine.scanner.force_resume())
        sc_row1.addWidget(self.skip_btn)

        self.bl_btn = QtWidgets.QPushButton("忽略")
        self.bl_btn.setIcon(make_icon("ban", "#D1D1D6", 12))
        self.bl_btn.setIconSize(QtCore.QSize(12, 12))
        self.bl_btn.setFixedHeight(26)
        self.bl_btn.setToolTip("加入黑名单并跳过当前频点")
        self.bl_btn.clicked.connect(self._on_blacklist_current)
        sc_row1.addWidget(self.bl_btn)
        sec_scan.add_layout(sc_row1)

        sc_row2 = QtWidgets.QHBoxLayout()
        sc_row2.setSpacing(6)
        sc_row2.addWidget(QtWidgets.QLabel("范围"))
        self.scan_lo = QtWidgets.QDoubleSpinBox()
        self.scan_lo.setFont(make_mono_font(9))
        self.scan_lo.setRange(24.0, 1764.0)
        self.scan_lo.setDecimals(2)
        self.scan_lo.setValue(438.00)
        self.scan_lo.setMaximumWidth(84)
        self.scan_hi = QtWidgets.QDoubleSpinBox()
        self.scan_hi.setFont(make_mono_font(9))
        self.scan_hi.setRange(24.0, 1764.0)
        self.scan_hi.setDecimals(2)
        self.scan_hi.setValue(440.00)
        self.scan_hi.setMaximumWidth(84)
        sc_row2.addWidget(self.scan_lo)
        sc_row2.addWidget(QtWidgets.QLabel("–"))
        sc_row2.addWidget(self.scan_hi)
        lbl_mhz = QtWidgets.QLabel("MHz")
        lbl_mhz.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 11px;")
        sc_row2.addWidget(lbl_mhz)
        sc_row2.addStretch(1)
        sec_scan.add_layout(sc_row2)

        sc_row3 = QtWidgets.QHBoxLayout()
        sc_row3.setSpacing(6)
        self.spur_chk = QtWidgets.QCheckBox("杂散抑制")
        self.spur_chk.setChecked(True)
        self.spur_chk.stateChanged.connect(lambda st: setattr(self.engine, "ignore_spurs", st == QtCore.Qt.Checked))
        sc_row3.addWidget(self.spur_chk)
        sc_row3.addStretch(1)
        btn_clr_bl = QtWidgets.QPushButton("清黑名单")
        btn_clr_bl.setFixedHeight(24)
        btn_clr_bl.setStyleSheet("padding: 0 8px; font-size: 11px;")
        btn_clr_bl.clicked.connect(self._on_clear_blacklist)
        sc_row3.addWidget(btn_clr_bl)
        btn_open_hm = QtWidgets.QPushButton("热力图")
        btn_open_hm.setIcon(make_icon("activity", "#D1D1D6", 12))
        btn_open_hm.setIconSize(QtCore.QSize(12, 12))
        btn_open_hm.setFixedHeight(24)
        btn_open_hm.setStyleSheet("padding: 0 8px; font-size: 11px;")
        btn_open_hm.clicked.connect(self._on_open_heatmap_tab)
        sc_row3.addWidget(btn_open_hm)
        sec_scan.add_layout(sc_row3)

        self.lbl_scan_status = QtWidgets.QLabel("扫频已关闭")
        self.lbl_scan_status.setStyleSheet("color: #FF9F0A; font-size: 11px;")
        sec_scan.add_widget(self.lbl_scan_status)

        self.scan_tabs = QtWidgets.QTabWidget()
        self.scan_tabs.setMinimumHeight(168)
        self.scan_tabs.setMaximumHeight(216)
        self.scan_tabs.tabBar().setStyleSheet(
            "QTabBar::tab { padding: 4px 10px; font-size: 11px; margin-bottom: 4px; }"
        )

        self.peaks_table = QtWidgets.QTableWidget(0, 3)
        self.peaks_table.setHorizontalHeaderLabels(["频率 (MHz)", "SNR", "带宽"])
        self._style_table(self.peaks_table)
        self.peaks_table.horizontalHeader().setStretchLastSection(True)
        self.peaks_table.setColumnWidth(0, 114)
        self.peaks_table.setColumnWidth(1, 66)
        self.peaks_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.peaks_table.cellClicked.connect(self._on_peak_clicked)
        self.scan_tabs.addTab(self.peaks_table, "峰值")

        self.hm_rank_table = QtWidgets.QTableWidget(0, 4)
        self.hm_rank_table.setHorizontalHeaderLabels(["频率", "占比", "SNR", "时长"])
        self._style_table(self.hm_rank_table)
        self.hm_rank_table.horizontalHeader().setStretchLastSection(True)
        self.hm_rank_table.setColumnWidth(0, 84)
        self.hm_rank_table.setColumnWidth(1, 48)
        self.hm_rank_table.setColumnWidth(2, 54)
        self.hm_rank_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.hm_rank_table.cellClicked.connect(self._on_hm_rank_clicked)
        self.scan_tabs.addTab(self.hm_rank_table, "排行")

        # Tab 3: User Favorites
        fav_tab = QtWidgets.QWidget()
        fav_tab.setStyleSheet("background: transparent;")
        fav_l = QtWidgets.QVBoxLayout(fav_tab)
        fav_l.setContentsMargins(0, 2, 0, 0)
        fav_l.setSpacing(6)

        fav_bar = QtWidgets.QHBoxLayout()
        fav_bar.setSpacing(6)
        self.fav_select_all_chk = QtWidgets.QCheckBox("全选")
        self.fav_select_all_chk.clicked.connect(self._on_fav_select_all_clicked)
        fav_bar.addWidget(self.fav_select_all_chk)
        fav_bar.addStretch(1)

        self.btn_fav_add = QtWidgets.QPushButton("收藏")
        self.btn_fav_add.setIcon(make_icon("star", "#FFD60A", 12))
        self.btn_fav_add.setIconSize(QtCore.QSize(12, 12))
        self.btn_fav_add.setFixedHeight(24)
        self.btn_fav_add.setStyleSheet("padding: 0 8px; font-size: 11px;")
        self.btn_fav_add.clicked.connect(self._on_fav_add_current)
        fav_bar.addWidget(self.btn_fav_add)

        self.btn_fav_del = QtWidgets.QPushButton("删除")
        self.btn_fav_del.setIcon(make_icon("trash", "#D1D1D6", 12))
        self.btn_fav_del.setIconSize(QtCore.QSize(12, 12))
        self.btn_fav_del.setFixedHeight(24)
        self.btn_fav_del.setStyleSheet(
            "QPushButton { padding: 0 8px; font-size: 11px; }"
            "QPushButton:hover { background-color: rgba(255, 69, 58, 0.22); border-color: #FF453A; color: #FF6961; }"
        )
        self.btn_fav_del.clicked.connect(self._on_fav_batch_delete)
        fav_bar.addWidget(self.btn_fav_del)
        fav_l.addLayout(fav_bar)

        self.fav_table = QtWidgets.QTableWidget(0, 4)
        self.fav_table.setHorizontalHeaderLabels(["", "频率", "模式", "备注"])
        self._style_table(self.fav_table)
        self.fav_table.horizontalHeader().setStretchLastSection(True)
        self.fav_table.setColumnWidth(0, 26)
        self.fav_table.setColumnWidth(1, 74)
        self.fav_table.setColumnWidth(2, 46)
        self.fav_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.fav_table.itemChanged.connect(self._on_fav_item_changed)
        self.fav_table.cellClicked.connect(self._on_fav_cell_clicked)
        self.fav_table.cellDoubleClicked.connect(self._on_fav_cell_double_clicked)
        fav_l.addWidget(self.fav_table, 1)

        self.scan_tabs.addTab(fav_tab, "收藏")
        self.scan_tabs.currentChanged.connect(self._on_scan_tab_changed)
        sec_scan.add_widget(self.scan_tabs)
        sb.addWidget(sec_scan)

        # === Module 4: Recorder ===
        sec_rec = CollapsibleSection("录制", expanded=True)

        rec_fmt_row = QtWidgets.QHBoxLayout()
        rec_fmt_row.setSpacing(8)
        rec_fmt_row.addWidget(QtWidgets.QLabel("格式"))
        self.rec_format_combo = QtWidgets.QComboBox()
        self.rec_format_combo.setMinimumWidth(0)
        self.rec_format_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.rec_format_combo.addItem("WAV 音频", "AUDIO")
        self.rec_format_combo.addItem("信道 IQ (.cf32)", "IQ_CH")
        self.rec_format_combo.addItem("原始 IQ (.cu8)", "IQ_RAW")
        self.rec_format_combo.addItem("WAV + 信道 IQ", "BOTH")
        self.rec_format_combo.currentIndexChanged.connect(self._on_rec_format_changed)
        rec_fmt_row.addWidget(self.rec_format_combo, 1)
        sec_rec.add_layout(rec_fmt_row)

        rec_toggles = QtWidgets.QGridLayout()
        rec_toggles.setSpacing(6)
        self.auto_rec_btn = QtWidgets.QPushButton("触发录制")
        self.auto_rec_btn.setObjectName("recBtn")
        self.auto_rec_btn.setIcon(make_icon("record", "#D1D1D6", 13))
        self.auto_rec_btn.setIconSize(QtCore.QSize(13, 13))
        self.auto_rec_btn.setCheckable(True)
        self.auto_rec_btn.setFixedHeight(28)
        self.auto_rec_btn.clicked.connect(self._on_rec_flags_changed)
        rec_toggles.addWidget(self.auto_rec_btn, 0, 0)

        self.man_rec_btn = QtWidgets.QPushButton("手动录制")
        self.man_rec_btn.setObjectName("recBtn")
        self.man_rec_btn.setIcon(make_icon("dot", "#FF6961", 12))
        self.man_rec_btn.setIconSize(QtCore.QSize(12, 12))
        self.man_rec_btn.setCheckable(True)
        self.man_rec_btn.setFixedHeight(28)
        self.man_rec_btn.clicked.connect(self._on_rec_flags_changed)
        rec_toggles.addWidget(self.man_rec_btn, 0, 1)

        self.bg_rec_btn = QtWidgets.QPushButton("后台多路触发录")
        self.bg_rec_btn.setObjectName("recBtn")
        self.bg_rec_btn.setIcon(make_icon("broadcast", "#D1D1D6", 13))
        self.bg_rec_btn.setIconSize(QtCore.QSize(13, 13))
        self.bg_rec_btn.setCheckable(True)
        self.bg_rec_btn.setFixedHeight(28)
        self.bg_rec_btn.clicked.connect(self._on_rec_flags_changed)
        rec_toggles.addWidget(self.bg_rec_btn, 1, 0, 1, 2)
        sec_rec.add_layout(rec_toggles)

        rec_sel_bar = QtWidgets.QHBoxLayout()
        rec_sel_bar.setSpacing(6)
        self.rec_select_all_chk = QtWidgets.QCheckBox("全选")
        self.rec_select_all_chk.clicked.connect(self._on_rec_select_all_clicked)
        rec_sel_bar.addWidget(self.rec_select_all_chk)

        self.lbl_rec_sel_count = QtWidgets.QLabel("0/0")
        self.lbl_rec_sel_count.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 11px;")
        rec_sel_bar.addWidget(self.lbl_rec_sel_count, 1)

        self.btn_rec_import = QtWidgets.QPushButton("导入")
        self.btn_rec_import.setIcon(make_icon("import", "#D1D1D6", 12))
        self.btn_rec_import.setIconSize(QtCore.QSize(12, 12))
        self.btn_rec_import.setFixedHeight(24)
        self.btn_rec_import.setStyleSheet("padding: 0 8px; font-size: 11px;")
        self.btn_rec_import.clicked.connect(self._on_import_rec_files)
        rec_sel_bar.addWidget(self.btn_rec_import)
        sec_rec.add_layout(rec_sel_bar)

        self.rec_table = QtWidgets.QTableWidget(0, 5)
        self.rec_table.setHorizontalHeaderLabels(["", "时间", "频率", "模式", "时长"])
        self._style_table(self.rec_table)
        self.rec_table.horizontalHeader().setStretchLastSection(True)
        self.rec_table.setColumnWidth(0, 26)
        self.rec_table.setColumnWidth(1, 60)
        self.rec_table.setColumnWidth(2, 74)
        self.rec_table.setColumnWidth(3, 52)
        self.rec_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.rec_table.setMinimumHeight(118)
        self.rec_table.setMaximumHeight(182)
        self.rec_table.itemChanged.connect(self._on_rec_item_changed)
        self.rec_table.cellDoubleClicked.connect(self._on_rec_double_clicked)
        sec_rec.add_widget(self.rec_table)

        rec_act = QtWidgets.QHBoxLayout()
        rec_act.setSpacing(6)
        btn_stop_play = QtWidgets.QPushButton("停播")
        btn_stop_play.setIcon(make_icon("stop", "#D1D1D6", 11))
        btn_stop_play.setIconSize(QtCore.QSize(11, 11))
        btn_stop_play.setFixedHeight(26)
        btn_stop_play.clicked.connect(stop_wav_file_playback)
        btn_open_dir = QtWidgets.QPushButton("目录")
        btn_open_dir.setIcon(make_icon("folder", "#D1D1D6", 12))
        btn_open_dir.setIconSize(QtCore.QSize(12, 12))
        btn_open_dir.setFixedHeight(26)
        btn_open_dir.clicked.connect(self._on_open_rec_dir)
        self.btn_merge_selected = QtWidgets.QPushButton("合并")
        self.btn_merge_selected.setIcon(make_icon("merge", "#D1D1D6", 12))
        self.btn_merge_selected.setIconSize(QtCore.QSize(12, 12))
        self.btn_merge_selected.setFixedHeight(26)
        self.btn_merge_selected.clicked.connect(self._on_merge_selected)
        rec_act.addWidget(btn_stop_play)
        rec_act.addWidget(btn_open_dir)
        rec_act.addWidget(self.btn_merge_selected)
        sec_rec.add_layout(rec_act)
        sb.addWidget(sec_rec)

        # === Module 5: Display ===
        sec_disp = CollapsibleSection("显示", expanded=True)
        df = QtWidgets.QGridLayout()
        df.setHorizontalSpacing(8)
        df.setVerticalSpacing(8)
        df.setColumnStretch(1, 1)

        disp_chk_row = QtWidgets.QHBoxLayout()
        disp_chk_row.setSpacing(12)
        self.bp_chk = QtWidgets.QCheckBox("波段标注")
        self.bp_chk.setChecked(True)
        self.bp_chk.stateChanged.connect(self._on_toggle_bandplan)
        self.bm_chk = QtWidgets.QCheckBox("收藏书签")
        self.bm_chk.setChecked(True)
        self.bm_chk.stateChanged.connect(self._on_toggle_bookmarks)
        disp_chk_row.addWidget(self.bp_chk)
        disp_chk_row.addWidget(self.bm_chk)
        disp_chk_row.addStretch(1)
        df.addLayout(disp_chk_row, 0, 0, 1, 3)

        mh_row = QtWidgets.QHBoxLayout()
        mh_row.setSpacing(8)
        self.max_hold_chk = QtWidgets.QCheckBox("峰值保持")
        self.max_hold_chk.setChecked(False)
        self.max_hold_chk.stateChanged.connect(self._on_toggle_max_hold)
        self.btn_clear_mh = QtWidgets.QPushButton("重置")
        self.btn_clear_mh.setFixedHeight(22)
        self.btn_clear_mh.setStyleSheet("padding: 0 8px; font-size: 11px;")
        self.btn_clear_mh.clicked.connect(self._on_clear_max_hold)
        mh_row.addWidget(self.max_hold_chk)
        mh_row.addStretch(1)
        mh_row.addWidget(self.btn_clear_mh)
        df.addLayout(mh_row, 1, 0, 1, 3)

        df.addWidget(QtWidgets.QLabel("步进"), 2, 0)
        self.snap_combo = QtWidgets.QComboBox()
        self.snap_combo.setFont(make_mono_font(9))
        self.snap_combo.setMinimumWidth(0)
        self.snap_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.snap_combo.addItem("自动", -1)
        self.snap_combo.addItem("关闭", 0)
        self.snap_combo.addItem("1.0 kHz", 1000)
        self.snap_combo.addItem("5.0 kHz", 5000)
        self.snap_combo.addItem("6.25 kHz", 6250)
        self.snap_combo.addItem("12.5 kHz", 12500)
        self.snap_combo.addItem("25.0 kHz", 25000)
        self.snap_combo.addItem("100.0 kHz", 100000)
        self.snap_combo.currentIndexChanged.connect(self._on_snap_changed)
        df.addWidget(self.snap_combo, 2, 1, 1, 2)

        df.addWidget(QtWidgets.QLabel("平滑"), 3, 0)
        self.fft_smooth_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.fft_smooth_slider.setRange(0, 85)
        self.fft_smooth_slider.setValue(25)
        self.fft_smooth_slider.valueChanged.connect(self._on_fft_smooth_changed)
        df.addWidget(self.fft_smooth_slider, 3, 1)
        self.fft_smooth_lbl = QtWidgets.QLabel("25%")
        self.fft_smooth_lbl.setFixedWidth(36)
        self.fft_smooth_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.fft_smooth_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        df.addWidget(self.fft_smooth_lbl, 3, 2)

        df.addWidget(QtWidgets.QLabel("配色"), 4, 0)
        self.wf_cmap_combo = QtWidgets.QComboBox()
        self.wf_cmap_combo.setMinimumWidth(0)
        self.wf_cmap_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for ck, (clabel, _, _) in WF_COLORMAPS.items():
            self.wf_cmap_combo.addItem(clabel, ck)
        self.wf_cmap_combo.currentIndexChanged.connect(self._on_wf_cmap_changed)
        df.addWidget(self.wf_cmap_combo, 4, 1, 1, 2)

        df.addWidget(QtWidgets.QLabel("瀑布下限"), 5, 0)
        self.wf_off_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.wf_off_slider.setRange(-15, 15)
        self.wf_off_slider.setValue(-2)
        self.wf_off_slider.valueChanged.connect(self._on_wf_levels_changed)
        df.addWidget(self.wf_off_slider, 5, 1, 1, 2)

        df.addWidget(QtWidgets.QLabel("动态范围"), 6, 0)
        self.wf_rng_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.wf_rng_slider.setRange(15, 55)
        self.wf_rng_slider.setValue(28)
        self.wf_rng_slider.valueChanged.connect(self._on_wf_levels_changed)
        df.addWidget(self.wf_rng_slider, 6, 1, 1, 2)
        sec_disp.add_layout(df)
        sb.addWidget(sec_disp)

        sb.addStretch(1)
        self.left_sidebar.setWidget(sb_container)

        # --- LEFT SIDEBAR PAGE 1: Dedicated 1090 MHz ADS-B Sidebar (Uses Shared Top Start Button) ---
        self.adsb_sidebar = QtWidgets.QScrollArea()
        self.adsb_sidebar.setObjectName("adsbSidebar")
        self.adsb_sidebar.setWidgetResizable(True)
        self.adsb_sidebar.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.adsb_sidebar.setMinimumWidth(320)
        self.adsb_sidebar.setMaximumWidth(420)

        asb_container = QtWidgets.QWidget()
        asb = QtWidgets.QVBoxLayout(asb_container)
        asb.setContentsMargins(10, 10, 10, 12)
        asb.setSpacing(10)

        # === ADS-B Module 1: Receiver ===
        sec_adsb_rx = CollapsibleSection("接收机", expanded=True)
        arx_form = QtWidgets.QGridLayout()
        arx_form.setHorizontalSpacing(8)
        arx_form.setVerticalSpacing(8)
        arx_form.setColumnStretch(1, 1)

        lbl_rx_info = QtWidgets.QLabel("1090.000 MHz · 2.400 MS/s")
        lbl_rx_info.setStyleSheet(
            f"{self._mono_css} color: #5AC8FA; font-weight: 600; font-size: 11px; "
            "background: #141519; border: 1px solid #2A2C34; border-radius: 6px; padding: 5px 8px;"
        )
        arx_form.addWidget(lbl_rx_info, 0, 0, 1, 3)

        arx_form.addWidget(QtWidgets.QLabel("增益"), 1, 0)
        self.adsb_gain_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.adsb_gain_slider.setRange(0, 496)
        self.adsb_gain_slider.setValue(480)
        self.adsb_gain_slider.valueChanged.connect(self._on_adsb_gain_changed)
        arx_form.addWidget(self.adsb_gain_slider, 1, 1)
        self.adsb_gain_lbl = QtWidgets.QLabel("48.0 dB")
        self.adsb_gain_lbl.setFixedWidth(54)
        self.adsb_gain_lbl.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        self.adsb_gain_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        arx_form.addWidget(self.adsb_gain_lbl, 1, 2)

        arx_row2 = QtWidgets.QHBoxLayout()
        arx_row2.setSpacing(8)
        self.adsb_agc_chk = QtWidgets.QCheckBox("AGC")
        self.adsb_agc_chk.stateChanged.connect(self._on_adsb_gain_changed)
        arx_row2.addWidget(self.adsb_agc_chk)
        arx_row2.addStretch(1)
        arx_row2.addWidget(QtWidgets.QLabel("PPM"))
        self.adsb_ppm_spin = QtWidgets.QSpinBox()
        self.adsb_ppm_spin.setFont(make_mono_font(9))
        self.adsb_ppm_spin.setRange(-200, 200)
        self.adsb_ppm_spin.setValue(14)
        self.adsb_ppm_spin.setFixedWidth(64)
        self.adsb_ppm_spin.valueChanged.connect(self._on_adsb_ppm_changed)
        arx_row2.addWidget(self.adsb_ppm_spin)
        arx_form.addLayout(arx_row2, 2, 0, 1, 3)

        sec_adsb_rx.add_layout(arx_form)
        asb.addWidget(sec_adsb_rx)

        # === ADS-B Module 2: Map Layers ===
        sec_adsb_map = CollapsibleSection("地图图层", expanded=True)
        amap_l = QtWidgets.QVBoxLayout()
        amap_l.setSpacing(8)

        style_row = QtWidgets.QHBoxLayout()
        style_row.setSpacing(8)
        style_row.addWidget(QtWidgets.QLabel("底图"))
        self.adsb_map_style_combo = QtWidgets.QComboBox()
        self.adsb_map_style_combo.addItem("深色地图", "AMAP_DARK")
        self.adsb_map_style_combo.addItem("浅色地图", "AMAP_LIGHT")
        self.adsb_map_style_combo.addItem("离线网格", "OFFLINE_RADAR")
        self.adsb_map_style_combo.currentIndexChanged.connect(self._on_adsb_map_options_changed)
        style_row.addWidget(self.adsb_map_style_combo, 1)
        amap_l.addLayout(style_row)

        layer_grid = QtWidgets.QGridLayout()
        layer_grid.setSpacing(6)
        self.chk_map_rings = QtWidgets.QCheckBox("距离环")
        self.chk_map_rings.setChecked(True)
        self.chk_map_rings.stateChanged.connect(self._on_adsb_map_options_changed)
        layer_grid.addWidget(self.chk_map_rings, 0, 0)

        self.chk_map_trails = QtWidgets.QCheckBox("航迹")
        self.chk_map_trails.setChecked(True)
        self.chk_map_trails.stateChanged.connect(self._on_adsb_map_options_changed)
        layer_grid.addWidget(self.chk_map_trails, 0, 1)

        self.chk_map_labels = QtWidgets.QCheckBox("标签")
        self.chk_map_labels.setChecked(True)
        self.chk_map_labels.stateChanged.connect(self._on_adsb_map_options_changed)
        layer_grid.addWidget(self.chk_map_labels, 1, 0)

        self.chk_map_airports = QtWidgets.QCheckBox("机场")
        self.chk_map_airports.setChecked(True)
        self.chk_map_airports.stateChanged.connect(self._on_adsb_map_options_changed)
        layer_grid.addWidget(self.chk_map_airports, 1, 1)
        amap_l.addLayout(layer_grid)

        self.chk_map_follow = QtWidgets.QCheckBox("跟随选中目标")
        self.chk_map_follow.setChecked(False)
        self.chk_map_follow.stateChanged.connect(self._on_adsb_map_options_changed)
        amap_l.addWidget(self.chk_map_follow)

        view_btns = QtWidgets.QHBoxLayout()
        view_btns.setSpacing(6)
        self.btn_map_home = QtWidgets.QPushButton("居中")
        self.btn_map_home.setIcon(make_icon("crosshair", "#D1D1D6", 13))
        self.btn_map_home.setIconSize(QtCore.QSize(13, 13))
        self.btn_map_home.setFixedHeight(26)
        self.btn_map_home.clicked.connect(lambda: self.adsb_map.center_on_home())
        self.btn_map_fit = QtWidgets.QPushButton("全览")
        self.btn_map_fit.setIcon(make_icon("fit", "#D1D1D6", 13))
        self.btn_map_fit.setIconSize(QtCore.QSize(13, 13))
        self.btn_map_fit.setFixedHeight(26)
        self.btn_map_fit.clicked.connect(lambda: self.adsb_map.fit_all_aircraft())
        view_btns.addWidget(self.btn_map_home)
        view_btns.addWidget(self.btn_map_fit)
        amap_l.addLayout(view_btns)

        home_grid = QtWidgets.QGridLayout()
        home_grid.setHorizontalSpacing(8)
        home_grid.setVerticalSpacing(6)
        home_grid.addWidget(QtWidgets.QLabel("纬度"), 0, 0)
        self.adsb_home_lat = QtWidgets.QDoubleSpinBox()
        self.adsb_home_lat.setFont(make_mono_font(9))
        self.adsb_home_lat.setRange(-85.0, 85.0)
        self.adsb_home_lat.setDecimals(4)
        self.adsb_home_lat.setSingleStep(0.01)
        self.adsb_home_lat.setValue(39.9042)
        home_grid.addWidget(self.adsb_home_lat, 0, 1)

        home_grid.addWidget(QtWidgets.QLabel("经度"), 1, 0)
        self.adsb_home_lon = QtWidgets.QDoubleSpinBox()
        self.adsb_home_lon.setFont(make_mono_font(9))
        self.adsb_home_lon.setRange(-180.0, 180.0)
        self.adsb_home_lon.setDecimals(4)
        self.adsb_home_lon.setSingleStep(0.01)
        self.adsb_home_lon.setValue(116.4074)
        home_grid.addWidget(self.adsb_home_lon, 1, 1)

        self.btn_map_apply_home = QtWidgets.QPushButton("应用")
        self.btn_map_apply_home.setIcon(make_icon("pin", "#D1D1D6", 12))
        self.btn_map_apply_home.setIconSize(QtCore.QSize(12, 12))
        self.btn_map_apply_home.clicked.connect(self._on_adsb_apply_home)
        home_grid.addWidget(self.btn_map_apply_home, 0, 2, 2, 1)
        amap_l.addLayout(home_grid)

        sec_adsb_map.add_layout(amap_l)
        asb.addWidget(sec_adsb_map)

        # === ADS-B Module 3: Filter & Export ===
        sec_adsb_flt = CollapsibleSection("筛选与导出", expanded=True)
        aflt_l = QtWidgets.QVBoxLayout()
        aflt_l.setSpacing(8)

        self.adsb_search_edit = QtWidgets.QLineEdit()
        self.adsb_search_edit.setPlaceholderText("筛选 ICAO / 航班号 / 航司")
        self.adsb_search_edit.setClearButtonEnabled(True)
        self.adsb_search_edit.textChanged.connect(lambda _: self._refresh_adsb_table(force=True))
        aflt_l.addWidget(self.adsb_search_edit)

        age_row = QtWidgets.QHBoxLayout()
        age_row.setSpacing(8)
        age_row.addWidget(QtWidgets.QLabel("超时"))
        self.adsb_age_combo = QtWidgets.QComboBox()
        self.adsb_age_combo.addItem("5 分钟", 300.0)
        self.adsb_age_combo.addItem("60 秒", 60.0)
        self.adsb_age_combo.addItem("15 分钟", 900.0)
        self.adsb_age_combo.currentIndexChanged.connect(lambda _: self._refresh_adsb_table(force=True))
        age_row.addWidget(self.adsb_age_combo, 1)

        self.chk_adsb_pos_only = QtWidgets.QCheckBox("仅已定位")
        self.chk_adsb_pos_only.stateChanged.connect(lambda _: self._refresh_adsb_table(force=True))
        age_row.addWidget(self.chk_adsb_pos_only)
        aflt_l.addLayout(age_row)

        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(6)
        btn_adsb_clear = QtWidgets.QPushButton("清空")
        btn_adsb_clear.setIcon(make_icon("refresh", "#D1D1D6", 12))
        btn_adsb_clear.setIconSize(QtCore.QSize(12, 12))
        btn_adsb_clear.setFixedHeight(26)
        btn_adsb_clear.clicked.connect(self._on_adsb_clear)
        btn_adsb_csv = QtWidgets.QPushButton("导出 CSV")
        btn_adsb_csv.setIcon(make_icon("export", "#D1D1D6", 12))
        btn_adsb_csv.setIconSize(QtCore.QSize(12, 12))
        btn_adsb_csv.setFixedHeight(26)
        btn_adsb_csv.clicked.connect(self._on_adsb_export_csv)
        act_row.addWidget(btn_adsb_clear)
        act_row.addWidget(btn_adsb_csv)
        aflt_l.addLayout(act_row)

        sec_adsb_flt.add_layout(aflt_l)
        asb.addWidget(sec_adsb_flt)

        # === ADS-B Module 4: Telemetry Statistics ===
        sec_adsb_stat = CollapsibleSection("统计", expanded=True)
        stat_box = QtWidgets.QFrame()
        stat_box.setStyleSheet("QFrame { background: #141519; border: 1px solid #2A2C34; border-radius: 6px; }")
        stl = QtWidgets.QVBoxLayout(stat_box)
        stl.setContentsMargins(10, 8, 10, 8)
        stl.setSpacing(4)
        self.lbl_adsb_stats_card = QtWidgets.QLabel(
            f"<div style='line-height:155%; color:#8E8E93; {self._mono_css} font-size:11px;'>"
            "在线目标 <b style='color:#5AC8FA;'>0</b> · 定位 0 · 累计 0<br>"
            "有效报文 <b style='color:#F2F2F7;'>0</b> · 0.0 /s · 纠错 0<br>"
            "最远距离 <b style='color:#BF9EFF;'>-- km</b>"
            "</div>"
        )
        self.lbl_adsb_stats_card.setTextFormat(QtCore.Qt.RichText)
        self.lbl_adsb_stats_card.setWordWrap(True)
        stl.addWidget(self.lbl_adsb_stats_card)
        sec_adsb_stat.add_widget(stat_box)
        asb.addWidget(sec_adsb_stat)

        asb.addStretch(1)
        self.adsb_sidebar.setWidget(asb_container)

        # Stacked Left Sidebar: Page 0 = Radio, Page 1 = ADS-B
        self.left_stack = QtWidgets.QStackedWidget()
        self.left_stack.setMinimumWidth(320)
        self.left_stack.setMaximumWidth(420)
        self.left_stack.addWidget(self.left_sidebar)
        self.left_stack.addWidget(self.adsb_sidebar)
        splitter.addWidget(self.left_stack)

        # --- RIGHT MAIN CANVAS (Refined macOS Pro Spectrum + Waterfall + Heatmap + ADS-B) ---
        right_w = QtWidgets.QWidget()
        right_l = QtWidgets.QVBoxLayout(right_w)
        right_l.setContentsMargins(8, 8, 10, 6)
        right_l.setSpacing(6)

        pg.setConfigOptions(antialias=False, background="#0D0E12", foreground="#7C7F89")

        self.spec_vb = SpectrumViewBox()
        self.spec_vb.freqClicked.connect(self._on_spec_freq_clicked)
        self.spec_plot = pg.PlotWidget(viewBox=self.spec_vb)
        self.spec_plot.showGrid(x=True, y=True, alpha=0.10)
        self.spec_plot.setLabel("left", "dBFS")
        self.spec_plot.getAxis("left").setWidth(46)
        self._style_plot_axes(self.spec_plot)
        self.spec_plot.setYRange(self._spec_min_db, self._spec_max_db, padding=0.0)
        self.spec_plot.setMenuEnabled(False)
        self.spec_plot.hideButtons()
        self.spec_plot.setToolTip("左键点击频谱或瀑布图切频")
        # Anti-aliased delicate sky-cyan FFT trace + subtle translucent fill + warm amber Max Hold
        self.max_hold_curve = self.spec_plot.plot(
            pen=pg.mkPen(255, 214, 10, 165, width=1.0),
            antialias=True,
        )
        self.max_hold_curve.setVisible(False)
        self.spec_curve = self.spec_plot.plot(
            pen=pg.mkPen("#5AC8FA", width=1.25),
            fillLevel=self._spec_min_db,
            brush=pg.mkBrush(10, 132, 255, 36),
            antialias=True,
        )
        self.floor_line = pg.InfiniteLine(angle=0, pos=-65, pen=pg.mkPen(48, 209, 88, 130, style=QtCore.Qt.DashLine, width=1.0))
        self.sq_line = pg.InfiniteLine(angle=0, pos=-56.5, pen=pg.mkPen(255, 159, 10, 175, style=QtCore.Qt.DotLine, width=1.1))
        self.vfo_line = pg.InfiniteLine(angle=90, pos=438.475, movable=True, pen=pg.mkPen("#FF453A", width=1.3))
        self.vfo_region = pg.LinearRegionItem(
            values=(438.4685, 438.4815),
            movable=False,
            brush=pg.mkBrush(90, 200, 250, 32),
            pen=pg.mkPen(90, 200, 250, 115),
        )
        # Floating frosted macOS-style VFO HUD badge
        self.bw_badge = pg.TextItem(
            text="438.4750 MHz · NFM · 13.0 kHz",
            color="#F2F2F7",
            anchor=(0.5, 0.0),
            fill=pg.mkBrush(22, 24, 30, 224),
            border=pg.mkPen(255, 255, 255, 34, width=1),
        )
        self.bw_badge.setFont(make_mono_font(8, bold=False))
        self.bw_badge.setZValue(30)
        self.spec_plot.addItem(self.vfo_region)
        self.spec_plot.addItem(self.floor_line)
        self.spec_plot.addItem(self.sq_line)
        self.spec_plot.addItem(self.vfo_line)
        self.spec_plot.addItem(self.bw_badge)
        self.vfo_line.sigPositionChanged.connect(self._on_vfo_line_dragged)

        # Side panel next to spectrum plot: Dual vertical Y-range sliders (Max / Min dBFS) + Auto
        spec_range_panel = QtWidgets.QFrame()
        spec_range_panel.setFixedWidth(72)
        spec_range_panel.setStyleSheet(
            "QFrame { background: #1C1D21; border: 1px solid #2A2C34; border-radius: 8px; }"
        )
        srp_l = QtWidgets.QVBoxLayout(spec_range_panel)
        srp_l.setContentsMargins(6, 8, 6, 8)
        srp_l.setSpacing(4)

        srp_hdr = QtWidgets.QHBoxLayout()
        srp_hdr.setSpacing(2)
        lbl_max_h = QtWidgets.QLabel("上限")
        lbl_max_h.setAlignment(QtCore.Qt.AlignCenter)
        lbl_max_h.setStyleSheet("border: none; color: #8E8E93; font-size: 10px;")
        lbl_min_h = QtWidgets.QLabel("下限")
        lbl_min_h.setAlignment(QtCore.Qt.AlignCenter)
        lbl_min_h.setStyleSheet("border: none; color: #8E8E93; font-size: 10px;")
        srp_hdr.addWidget(lbl_max_h)
        srp_hdr.addWidget(lbl_min_h)
        srp_l.addLayout(srp_hdr)

        srp_sliders = QtWidgets.QHBoxLayout()
        srp_sliders.setSpacing(4)
        self.spec_max_slider = QtWidgets.QSlider(QtCore.Qt.Vertical)
        self.spec_max_slider.setRange(-60, 10)
        self.spec_max_slider.setValue(self._spec_max_db)
        self.spec_max_slider.setToolTip("频谱上限 (dBFS)")
        self.spec_max_slider.valueChanged.connect(self._on_spec_max_changed)

        self.spec_min_slider = QtWidgets.QSlider(QtCore.Qt.Vertical)
        self.spec_min_slider.setRange(-120, -20)
        self.spec_min_slider.setValue(self._spec_min_db)
        self.spec_min_slider.setToolTip("频谱下限 (dBFS)")
        self.spec_min_slider.valueChanged.connect(self._on_spec_min_changed)

        srp_sliders.addWidget(self.spec_max_slider, 1, QtCore.Qt.AlignHCenter)
        srp_sliders.addWidget(self.spec_min_slider, 1, QtCore.Qt.AlignHCenter)
        srp_l.addLayout(srp_sliders, 1)

        srp_vals = QtWidgets.QHBoxLayout()
        srp_vals.setSpacing(2)
        self.spec_max_lbl = QtWidgets.QLabel(f"{self._spec_max_db}")
        self.spec_max_lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.spec_max_lbl.setStyleSheet(f"border: none; color: #5AC8FA; {self._mono_css} font-size: 10px;")
        self.spec_min_lbl = QtWidgets.QLabel(f"{self._spec_min_db}")
        self.spec_min_lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.spec_min_lbl.setStyleSheet(f"border: none; color: #8E8E93; {self._mono_css} font-size: 10px;")
        srp_vals.addWidget(self.spec_max_lbl)
        srp_vals.addWidget(self.spec_min_lbl)
        srp_l.addLayout(srp_vals)

        self.btn_spec_auto = QtWidgets.QPushButton("自动")
        self.btn_spec_auto.setFixedHeight(22)
        self.btn_spec_auto.setStyleSheet("padding: 0 4px; font-size: 10px;")
        self.btn_spec_auto.setToolTip("按当前底噪自动适配显示范围")
        self.btn_spec_auto.clicked.connect(self._on_spec_range_auto)
        srp_l.addWidget(self.btn_spec_auto)

        spec_row_w = QtWidgets.QWidget()
        spec_row_l = QtWidgets.QHBoxLayout(spec_row_w)
        spec_row_l.setContentsMargins(0, 0, 0, 0)
        spec_row_l.setSpacing(8)
        spec_row_l.addWidget(self.spec_plot, 1)
        spec_row_l.addWidget(spec_range_panel)

        self.wf_plot = pg.PlotWidget()
        self.wf_plot.setLabel("left", "时间")
        self.wf_plot.getAxis("left").setWidth(46)
        self.wf_plot.setLabel("bottom", "频率", units="MHz")
        self._style_plot_axes(self.wf_plot)
        self.wf_plot.setXLink(self.spec_plot)
        self.wf_plot.invertY(True)
        self.wf_plot.setMenuEnabled(False)
        self.wf_plot.hideButtons()
        self.wf_plot.setMouseEnabled(x=False, y=False)
        self.wf_item = pg.ImageItem()
        cmap = pg.ColorMap(WF_POS, WF_COLORS)
        self.wf_item.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self.wf_plot.addItem(self.wf_item)
        self.wf_vfo_line = pg.InfiniteLine(angle=90, pos=438.475, pen=pg.mkPen("#FF453A", width=1.1))
        self.wf_plot.addItem(self.wf_vfo_line)
        self.wf_plot.scene().sigMouseClicked.connect(self._on_wf_clicked)

        # Aligned waterfall color scale strip (72px width -> exact X-axis alignment with spectrum)
        self.wf_scale = _WaterfallScaleWidget()
        wf_row_w = QtWidgets.QWidget()
        wf_row_l = QtWidgets.QHBoxLayout(wf_row_w)
        wf_row_l.setContentsMargins(0, 0, 0, 0)
        wf_row_l.setSpacing(8)
        wf_row_l.addWidget(self.wf_plot, 1)
        wf_row_l.addWidget(self.wf_scale)

        vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        vsplit.setHandleWidth(6)
        vsplit.addWidget(spec_row_w)
        vsplit.addWidget(wf_row_w)
        vsplit.setSizes([310, 460])

        # --- Tab 2: Active-Frequency Heatmap ---
        self.hm_tab = QtWidgets.QWidget()
        hm_lay = QtWidgets.QVBoxLayout(self.hm_tab)
        hm_lay.setContentsMargins(0, 4, 0, 2)
        hm_lay.setSpacing(8)

        hm_ctrl = QtWidgets.QHBoxLayout()
        hm_ctrl.setSpacing(8)
        self.lbl_hm_summary = QtWidgets.QLabel("0 频点 · 00:00 · 438.00–440.00 MHz")
        self.lbl_hm_summary.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
        hm_ctrl.addWidget(self.lbl_hm_summary, 1)

        hm_ctrl.addWidget(QtWidgets.QLabel("范围"))
        self.hm_scope_combo = QtWidgets.QComboBox()
        self.hm_scope_combo.addItem("当前波段", "AUTO")
        self.hm_scope_combo.addItem("全部频段", "ALL")
        self.hm_scope_combo.currentIndexChanged.connect(lambda _: self._refresh_heatmap_views(force=True))
        hm_ctrl.addWidget(self.hm_scope_combo)

        hm_ctrl.addWidget(QtWidgets.QLabel("指标"))
        self.hm_metric_combo = QtWidgets.QComboBox()
        self.hm_metric_combo.addItem("活跃占比 (%)", "duty")
        self.hm_metric_combo.addItem("峰值 SNR (dB)", "snr")
        self.hm_metric_combo.addItem("累计时长 (s)", "airtime")
        self.hm_metric_combo.currentIndexChanged.connect(lambda _: self._refresh_heatmap_views(force=True))
        hm_ctrl.addWidget(self.hm_metric_combo)

        btn_hm_clear = QtWidgets.QPushButton("清空")
        btn_hm_clear.setIcon(make_icon("refresh", "#D1D1D6", 12))
        btn_hm_clear.setIconSize(QtCore.QSize(12, 12))
        btn_hm_clear.setFixedHeight(26)
        btn_hm_clear.clicked.connect(self._on_hm_clear)
        hm_ctrl.addWidget(btn_hm_clear)

        btn_hm_csv = QtWidgets.QPushButton("导出 CSV")
        btn_hm_csv.setIcon(make_icon("export", "#D1D1D6", 12))
        btn_hm_csv.setIconSize(QtCore.QSize(12, 12))
        btn_hm_csv.setFixedHeight(26)
        btn_hm_csv.clicked.connect(self._on_hm_export_csv)
        hm_ctrl.addWidget(btn_hm_csv)

        btn_hm_png = QtWidgets.QPushButton("保存图像")
        btn_hm_png.setIcon(make_icon("image", "#D1D1D6", 12))
        btn_hm_png.setIconSize(QtCore.QSize(12, 12))
        btn_hm_png.setFixedHeight(26)
        btn_hm_png.clicked.connect(self._on_hm_export_png)
        hm_ctrl.addWidget(btn_hm_png)
        hm_lay.addLayout(hm_ctrl)

        # Upper plot: 1D Frequency Activity Distribution
        self.hm_bar_vb = SpectrumViewBox()
        self.hm_bar_vb.freqClicked.connect(self._on_hm_freq_clicked)
        self.hm_bar_plot = pg.PlotWidget(viewBox=self.hm_bar_vb)
        self.hm_bar_plot.showGrid(x=True, y=True, alpha=0.10)
        self.hm_bar_plot.setLabel("left", "占比", units="%")
        self._style_plot_axes(self.hm_bar_plot)
        self.hm_bar_plot.setMenuEnabled(False)
        self.hm_bar_plot.hideButtons()
        self.hm_bar_item = pg.BarGraphItem(x=[], height=[], width=0.015, brush=pg.mkBrush("#F8861E"))
        self.hm_bar_plot.addItem(self.hm_bar_item)
        self.hm_vfo_line1 = pg.InfiniteLine(angle=90, pos=438.475, pen=pg.mkPen("#FF453A", style=QtCore.Qt.DashLine, width=1.1))
        self.hm_bar_plot.addItem(self.hm_vfo_line1)

        # Lower plot: 2D Time x Frequency Activity Heatmap
        self.hm_2d_vb = SpectrumViewBox()
        self.hm_2d_vb.freqClicked.connect(self._on_hm_freq_clicked)
        self.hm_2d_plot = pg.PlotWidget(viewBox=self.hm_2d_vb)
        self.hm_2d_plot.showGrid(x=True, y=False, alpha=0.10)
        self.hm_2d_plot.setLabel("left", "距今", units="s")
        self.hm_2d_plot.setLabel("bottom", "频率", units="MHz")
        self._style_plot_axes(self.hm_2d_plot)
        self.hm_2d_plot.setXLink(self.hm_bar_plot)
        self.hm_2d_plot.invertY(True)
        self.hm_2d_plot.setMenuEnabled(False)
        self.hm_2d_plot.hideButtons()
        self.hm_2d_item = pg.ImageItem()
        hm_cmap = pg.ColorMap(HM_POS, HM_COLORS)
        self.hm_2d_item.setLookupTable(hm_cmap.getLookupTable(0.0, 1.0, 256))
        self.hm_2d_plot.addItem(self.hm_2d_item)
        self.hm_vfo_line2 = pg.InfiniteLine(angle=90, pos=438.475, pen=pg.mkPen("#FF453A", style=QtCore.Qt.DashLine, width=1.1))
        self.hm_2d_plot.addItem(self.hm_vfo_line2)

        self.hm_vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.hm_vsplit.setHandleWidth(6)
        self.hm_vsplit.addWidget(self.hm_bar_plot)
        self.hm_vsplit.addWidget(self.hm_2d_plot)
        self.hm_vsplit.setSizes([280, 440])
        hm_lay.addWidget(self.hm_vsplit, 1)

        hm_legend = QtWidgets.QHBoxLayout()
        hm_legend.setContentsMargins(2, 0, 2, 0)
        hm_legend.setSpacing(8)
        hm_legend.addStretch(1)
        lbl_sc_lo = QtWidgets.QLabel("SNR  0 dB")
        lbl_sc_lo.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 10px;")
        lbl_sc_hi = QtWidgets.QLabel("+32 dB")
        lbl_sc_hi.setStyleSheet(f"{self._mono_css} color: #F5E6A3; font-size: 10px;")
        hm_legend.addWidget(lbl_sc_lo)
        hm_legend.addWidget(_ThermalLegendBar())
        hm_legend.addWidget(lbl_sc_hi)
        hm_lay.addLayout(hm_legend)

        # --- RIGHT WORKSPACE PAGE 0: General Radio Tabs ---
        self.right_tabs = QtWidgets.QTabWidget()
        self.right_tabs.setIconSize(QtCore.QSize(13, 13))
        self.right_tabs.addTab(vsplit, make_icon("spectrum", "#D1D1D6", 13), "频谱与瀑布图")
        self.right_tabs.addTab(self.hm_tab, make_icon("activity", "#D1D1D6", 13), "活跃频点热力图")
        self.right_tabs.currentChanged.connect(self._on_right_tab_changed)

        # --- RIGHT WORKSPACE PAGE 1: Dedicated 1090 MHz ADS-B Map + Flight Table ---
        self.adsb_workspace = QtWidgets.QWidget()
        adsb_ws_l = QtWidgets.QVBoxLayout(self.adsb_workspace)
        adsb_ws_l.setContentsMargins(0, 0, 0, 0)
        adsb_ws_l.setSpacing(0)

        self.adsb_map = AdsbMapWidget()
        self.adsb_map.aircraftClicked.connect(self._on_adsb_map_clicked)

        adsb_bottom = QtWidgets.QWidget()
        adsb_bot_l = QtWidgets.QVBoxLayout(adsb_bottom)
        adsb_bot_l.setContentsMargins(0, 6, 0, 0)
        adsb_bot_l.setSpacing(6)

        self.adsb_table = QtWidgets.QTableWidget(0, 11)
        self.adsb_table.setHorizontalHeaderLabels([
            "ICAO", "航班 / 航司", "归属 / 机型", "高度",
            "地速", "航向", "升降率", "距离", "经纬度",
            "应答机", "报文 / 距今",
        ])
        self._style_table(self.adsb_table)
        self.adsb_table.horizontalHeader().setStretchLastSection(True)
        col_widths = [62, 128, 102, 118, 114, 72, 68, 62, 144, 76]
        for ci, cw in enumerate(col_widths):
            self.adsb_table.setColumnWidth(ci, cw)
        self.adsb_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.adsb_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.adsb_table.cellClicked.connect(self._on_adsb_row_clicked)
        self.adsb_table.cellDoubleClicked.connect(self._on_adsb_row_double_clicked)
        adsb_bot_l.addWidget(self.adsb_table, 1)

        adsb_detail_box = QtWidgets.QFrame()
        adsb_detail_box.setMinimumHeight(98)
        adsb_detail_box.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        adsb_detail_box.setStyleSheet("QFrame { background: #1C1D21; border: 1px solid #2A2C34; border-radius: 8px; }")
        adl = QtWidgets.QVBoxLayout(adsb_detail_box)
        adl.setContentsMargins(12, 8, 12, 8)
        adl.setSpacing(2)
        self.lbl_adsb_detail = QtWidgets.QLabel(
            f"<span style='color:#8E8E93; {self._mono_css} font-size:11px;'>选择目标查看报文详情</span>"
        )
        self.lbl_adsb_detail.setTextFormat(QtCore.Qt.RichText)
        self.lbl_adsb_detail.setWordWrap(True)
        adl.addWidget(self.lbl_adsb_detail)
        adsb_bot_l.addWidget(adsb_detail_box)

        self.adsb_vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.adsb_vsplit.setHandleWidth(6)
        self.adsb_vsplit.addWidget(self.adsb_map)
        self.adsb_vsplit.addWidget(adsb_bottom)
        self.adsb_vsplit.setSizes([455, 325])
        self.adsb_vsplit.setStretchFactor(0, 3)
        self.adsb_vsplit.setStretchFactor(1, 2)
        adsb_ws_l.addWidget(self.adsb_vsplit)

        self.right_stack = QtWidgets.QStackedWidget()
        self.right_stack.addWidget(self.right_tabs)
        self.right_stack.addWidget(self.adsb_workspace)
        right_l.addWidget(self.right_stack)

        splitter.addWidget(right_w)
        splitter.setSizes([336, 1084])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        outer.addWidget(splitter, 1)

        # Status Bar
        self.status_lbl = QtWidgets.QLabel("就绪")
        self.status_lbl.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 11px; padding-left: 6px;")
        self.statusBar().addWidget(self.status_lbl, 1)
        self._combo_chevron_filter = ComboChevronFilter(self)
        for cb in self.findChildren(QtWidgets.QComboBox):
            cb.installEventFilter(self._combo_chevron_filter)
            style_combobox_popup(cb)
        self._disable_sidebar_wheel_selection()
        self._refresh_favorites_table()
        self._sync_top_fav_btn(force=True)
        self.spec_plot.setXRange(438.0, 439.15, padding=0.0)
        self._refresh_overlays()

    def _disable_sidebar_wheel_selection(self):
        """Block mouse-wheel selection on every ComboBox, SpinBox, Slider, and TabBar in both left sidebars."""
        target_types = (
            QtWidgets.QComboBox,
            QtWidgets.QAbstractSpinBox,
            QtWidgets.QSlider,
            QtWidgets.QTabBar,
        )
        for sidebar in (self.left_sidebar, self.adsb_sidebar):
            blocker = _SidebarWheelBlocker(sidebar, self)
            self._wheel_filters.append(blocker)
            root = sidebar.widget()
            if root is None:
                continue
            for w in root.findChildren(target_types):
                w.setFocusPolicy(QtCore.Qt.StrongFocus)
                w.installEventFilter(blocker)
                if isinstance(w, QtWidgets.QAbstractSpinBox) and w.lineEdit() is not None:
                    w.lineEdit().installEventFilter(blocker)

    # =========================================================================
    # Spectrum Y-Axis Range Sliders & Persistent Settings
    # =========================================================================

    def _apply_spec_y_range(self, min_db: int, max_db: int):
        mn = int(max(-120, min(-20, min_db)))
        mx = int(max(-60, min(10, max_db)))
        if mx - mn < 10:
            mx = min(10, mn + 10)
            mn = min(mn, mx - 10)
        self._spec_min_db = mn
        self._spec_max_db = mx

        self.spec_max_slider.blockSignals(True)
        self.spec_min_slider.blockSignals(True)
        self.spec_max_slider.setValue(mx)
        self.spec_min_slider.setValue(mn)
        self.spec_max_slider.blockSignals(False)
        self.spec_min_slider.blockSignals(False)

        self.spec_max_lbl.setText(f"{mx}")
        self.spec_min_lbl.setText(f"{mn}")
        self.spec_plot.setYRange(mn, mx, padding=0.0)
        self.spec_curve.setFillLevel(mn)
        self._last_bp_key = None
        self._refresh_overlays()
        self._schedule_save_settings()

    def _on_spec_max_changed(self, val: int):
        mn = self._spec_min_db
        mx = int(val)
        if mx - mn < 10:
            mn = max(-120, mx - 10)
            mx = max(mx, mn + 10)
        self._apply_spec_y_range(mn, mx)

    def _on_spec_min_changed(self, val: int):
        mn = int(val)
        mx = self._spec_max_db
        if mx - mn < 10:
            mx = min(10, mn + 10)
            mn = min(mn, mx - 10)
        self._apply_spec_y_range(mn, mx)

    def _on_spec_range_auto(self):
        fl = float(self._last_floor_db)
        new_min = int(max(-120, min(-20, round(fl - 8.0))))
        new_max = int(max(new_min + 20, min(10, round(fl + 52.0))))
        self._apply_spec_y_range(new_min, new_max)
        self.status_lbl.setText(f"频谱显示范围已自动适配为 [{new_min}, {new_max}] dBFS（当前底噪 {fl:.1f} dBFS）")

    def _schedule_save_settings(self, *_args):
        if self._loading_settings:
            return
        self._save_settings_timer.start(800)

    def _current_sample_rate(self) -> int:
        idx = max(0, min(len(self._rate_values) - 1, int(self.rate_slider.value())))
        return self._rate_values[idx]

    def _set_sample_rate_slider(self, sr_hz: int):
        # Snap to exact match or nearest supported rate
        best_idx = min(range(len(self._rate_values)), key=lambda i: abs(self._rate_values[i] - int(sr_hz)))
        self.rate_slider.blockSignals(True)
        self.rate_slider.setValue(best_idx)
        self.rate_slider.blockSignals(False)
        self._applied_rate_idx = best_idx
        self.rate_lbl.setText(SUPPORTED_RATES[self._rate_values[best_idx]]["label"])

    def _collect_settings(self) -> dict:
        freq_hz = self._saved_radio_vfo_hz if self._app_mode == "ADSB" else self.freq_widget.frequency_hz
        sr = self._saved_radio_sr if self._app_mode == "ADSB" else self._current_sample_rate()
        return {
            "app_mode": self._app_mode,
            "window_w": int(self.width()),
            "window_h": int(self.height()),
            "sidebar_visible": bool(self.menu_btn.isChecked()),
            # Radio Source & Audio
            "freq_hz": int(freq_hz),
            "sample_rate": int(sr),
            "gain_db": round(self.gain_slider.value() / 10.0, 1),
            "agc": bool(self.agc_chk.isChecked()),
            "ppm": int(self.ppm_spin.value()),
            "volume": int(self.vol_slider.value()),
            "muted": bool(self.mute_btn.isChecked()),
            "audio_device_id": int(self.audio_dev_combo.currentData() if self.audio_dev_combo.currentData() is not None else -1),
            # Demodulator & per-mode bandwidth + Audio Clarity Filters
            "mode_req": str(self.engine.mode_req),
            "bw_per_mode_hz": {
                "WFM": float(self.engine.get_current_bandwidth_hz("WFM")),
                "NFM": float(self.engine.get_current_bandwidth_hz("NFM")),
                "AM": float(self.engine.get_current_bandwidth_hz("AM")),
                "USB": float(self.engine.get_current_bandwidth_hz("USB")),
                "LSB": float(self.engine.get_current_bandwidth_hz("LSB")),
                "CW": float(self.engine.get_current_bandwidth_hz("CW")),
            },
            "squelch_db": round(self.sq_slider.value() / 10.0, 1),
            "cw_bfo_hz": int(self.bfo_slider.value()),
            "deemp_mode": str(self.deemp_combo.currentData() or "50us"),
            "dnr_level": int(self.dnr_combo.currentData() or 0),
            "audio_hp": bool(self.chk_audio_hp.isChecked()),
            "audio_lp": bool(self.chk_audio_lp.isChecked()),
            "if_nb": bool(self.chk_if_nb.isChecked()),
            # Scanner
            "scan_mode": str(self.scan_combo.currentData() or "OFF"),
            "scan_lo_mhz": round(float(self.scan_lo.value()), 2),
            "scan_hi_mhz": round(float(self.scan_hi.value()), 2),
            "ignore_spurs": bool(self.spur_chk.isChecked()),
            "blacklist_mhz": list(self.engine.scanner.blacklist_mhz),
            # Recorder
            "record_format": str(self.rec_format_combo.currentData() or "AUDIO"),
            "auto_trigger_rec": bool(self.auto_rec_btn.isChecked()),
            "bg_multi_rec": bool(self.bg_rec_btn.isChecked()),
            # Spectrum & Display
            "spec_min_db": int(self._spec_min_db),
            "spec_max_db": int(self._spec_max_db),
            "show_bandplan": bool(self.bp_chk.isChecked()),
            "show_bookmarks": bool(self.bm_chk.isChecked()),
            "max_hold": bool(self.max_hold_chk.isChecked()),
            "fft_smooth_pct": int(self.fft_smooth_slider.value()),
            "snap_hz": int(self.snap_combo.currentData() if self.snap_combo.currentData() is not None else -1),
            "wf_cmap": str(self.wf_cmap_combo.currentData() or "CLASSIC"),
            "wf_offset_db": int(self.wf_off_slider.value()),
            "wf_range_db": int(self.wf_rng_slider.value()),
            # ADS-B Mode
            "adsb_gain_db": round(self.adsb_gain_slider.value() / 10.0, 1),
            "adsb_agc": bool(self.adsb_agc_chk.isChecked()),
            "adsb_map_style": str(self.adsb_map_style_combo.currentData() or "AMAP_DARK"),
            "adsb_show_rings": bool(self.chk_map_rings.isChecked()),
            "adsb_show_trails": bool(self.chk_map_trails.isChecked()),
            "adsb_show_labels": bool(self.chk_map_labels.isChecked()),
            "adsb_show_airports": bool(self.chk_map_airports.isChecked()),
            "adsb_follow_selected": bool(self.chk_map_follow.isChecked()),
            "adsb_home_lat": round(float(self.adsb_home_lat.value()), 4),
            "adsb_home_lon": round(float(self.adsb_home_lon.value()), 4),
            "adsb_map_zoom": int(self.adsb_map.zoom),
            "adsb_max_age_sec": float(self.adsb_age_combo.currentData() or 300.0),
            "adsb_pos_only": bool(self.chk_adsb_pos_only.isChecked()),
        }

    def _save_settings_now(self):
        if self._loading_settings:
            return
        save_settings(self._collect_settings(), self._settings_path)

    def _load_and_apply_settings(self):
        cfg = load_settings(self._settings_path)
        self._loading_settings = True
        try:
            # 1. Window size & sidebar visibility
            w = max(960, min(3840, int(cfg.get("window_w", 1420))))
            h = max(620, min(2160, int(cfg.get("window_h", 880))))
            self.resize(w, h)
            sb_vis = bool(cfg.get("sidebar_visible", True))
            self.menu_btn.setChecked(sb_vis)
            self.left_stack.setVisible(sb_vis)

            # 2. Radio Source & Audio
            sr_val = int(cfg.get("sample_rate", 1_152_000))
            self._set_sample_rate_slider(sr_val)
            self._saved_radio_sr = self._current_sample_rate()

            gain_i = int(round(max(0.0, min(49.6, float(cfg.get("gain_db", 32.8)))) * 10.0))
            self.gain_slider.setValue(gain_i)
            self.agc_chk.setChecked(bool(cfg.get("agc", False)))
            self._on_gain_changed()

            ppm_v = int(max(-200, min(200, int(cfg.get("ppm", 14)))))
            self.ppm_spin.setValue(ppm_v)
            self.adsb_ppm_spin.setValue(ppm_v)
            self.engine.set_ppm(ppm_v)

            vol_v = int(max(0, min(120, int(cfg.get("volume", 75)))))
            self.vol_slider.setValue(vol_v)
            self.engine.set_volume(vol_v / 100.0)
            muted_v = bool(cfg.get("muted", False))
            self.mute_btn.setChecked(muted_v)
            self._on_toggle_mute(muted_v)

            dev_id = int(cfg.get("audio_device_id", -1))
            idx_dev = self.audio_dev_combo.findData(dev_id)
            if idx_dev >= 0:
                self.audio_dev_combo.setCurrentIndex(idx_dev)
                self.engine.set_audio_device(dev_id)

            # 3. Frequency & Per-mode bandwidths & Demod mode
            freq_hz = int(max(24_000_000, min(1_764_000_000, int(cfg.get("freq_hz", 438_475_000)))))
            self._saved_radio_vfo_hz = freq_hz
            self._updating_ui = True
            self.freq_widget.set_frequency_hz(freq_hz, emit_signal=False)
            self._updating_ui = False
            f_mhz = freq_hz / 1e6
            self.engine.tune_vfo(f_mhz, recenter_if_outside=True)
            self.lbl_band_usage.setText(f"波段: {describe_freq_band(f_mhz)}")

            bw_map = cfg.get("bw_per_mode_hz") or {}
            if isinstance(bw_map, dict):
                if "WFM" in bw_map:
                    self.engine.wfm.set_bw(float(bw_map["WFM"]) * 0.5)
                if "NFM" in bw_map:
                    self.engine.nfm.set_bw(float(bw_map["NFM"]) * 0.5)
                if "AM" in bw_map:
                    self.engine.am.set_bw(float(bw_map["AM"]) * 0.5)
                if "USB" in bw_map:
                    self.engine.usb.set_bw(float(bw_map["USB"]))
                if "LSB" in bw_map:
                    self.engine.lsb.set_bw(float(bw_map["LSB"]))
                if "CW" in bw_map:
                    self.engine.cw.set_bw(float(bw_map["CW"]) * 0.5)

            req_mode = str(cfg.get("mode_req", "AUTO")).upper()
            if req_mode not in self.mode_btns:
                req_mode = "AUTO"
            self.mode_btns[req_mode].setChecked(True)
            self.engine.set_mode(req_mode)
            act_m = self.engine.active_mode
            self._sync_bw_controls(act_m, self.engine.get_current_bandwidth_hz(act_m))
            self.lbl_mode_badge.setText(f"{act_m} · AUTO" if req_mode == "AUTO" else f"{act_m} · 锁定")

            sq_i = int(round(max(3.0, min(25.0, float(cfg.get("squelch_db", 8.5)))) * 10.0))
            self.sq_slider.setValue(sq_i)
            self._on_squelch_changed(sq_i)

            bfo_v = int(max(400, min(1000, int(cfg.get("cw_bfo_hz", 700)))))
            self.bfo_slider.setValue(bfo_v)
            self._on_bfo_changed(bfo_v)

            idx_dnr = self.dnr_combo.findData(int(cfg.get("dnr_level", 0)))
            if idx_dnr >= 0:
                self.dnr_combo.setCurrentIndex(idx_dnr)
            idx_de = self.deemp_combo.findData(str(cfg.get("deemp_mode", "50us")))
            if idx_de >= 0:
                self.deemp_combo.setCurrentIndex(idx_de)
            self.chk_audio_hp.setChecked(bool(cfg.get("audio_hp", True)))
            self.chk_audio_lp.setChecked(bool(cfg.get("audio_lp", False)))
            self.chk_if_nb.setChecked(bool(cfg.get("if_nb", False)))
            self._on_audio_filters_changed()

            # 4. Scanner settings
            self.scan_lo.setValue(float(cfg.get("scan_lo_mhz", 438.0)))
            self.scan_hi.setValue(float(cfg.get("scan_hi_mhz", 440.0)))
            self.spur_chk.setChecked(bool(cfg.get("ignore_spurs", True)))
            self.engine.ignore_spurs = self.spur_chk.isChecked()
            bl = cfg.get("blacklist_mhz") or []
            if isinstance(bl, list):
                self.engine.scanner.blacklist_mhz = [round(float(x), 4) for x in bl if isinstance(x, (int, float))]
            idx_sm = self.scan_combo.findData(str(cfg.get("scan_mode", "OFF")).upper())
            if idx_sm >= 0:
                self.scan_combo.setCurrentIndex(idx_sm)
                self.engine.scanner.set_mode(self.scan_combo.currentData(), self.scan_lo.value(), self.scan_hi.value())

            # 5. Recorder settings
            idx_rf = self.rec_format_combo.findData(str(cfg.get("record_format", "AUDIO")).upper())
            if idx_rf >= 0:
                self.rec_format_combo.setCurrentIndex(idx_rf)
                self.engine.recorder.set_record_format(self.rec_format_combo.currentData())
            self.auto_rec_btn.setChecked(bool(cfg.get("auto_trigger_rec", False)))
            self.bg_rec_btn.setChecked(bool(cfg.get("bg_multi_rec", False)))
            self._on_rec_flags_changed()

            # 6. Spectrum & Waterfall Display settings
            self.bp_chk.setChecked(bool(cfg.get("show_bandplan", True)))
            self._show_bandplan = self.bp_chk.isChecked()
            self.bm_chk.setChecked(bool(cfg.get("show_bookmarks", True)))
            self._show_bookmarks = self.bm_chk.isChecked()
            self.max_hold_chk.setChecked(bool(cfg.get("max_hold", False)))
            self._max_hold_enabled = self.max_hold_chk.isChecked()
            self.max_hold_curve.setVisible(self._max_hold_enabled)

            sm_pct = int(max(0, min(85, int(cfg.get("fft_smooth_pct", 25)))))
            self.fft_smooth_slider.setValue(sm_pct)
            self._fft_smooth_alpha = sm_pct / 100.0
            self.fft_smooth_lbl.setText(f"{sm_pct}%")

            snap_v = int(cfg.get("snap_hz", -1))
            idx_snap = self.snap_combo.findData(snap_v)
            if idx_snap >= 0:
                self.snap_combo.setCurrentIndex(idx_snap)
            self._snap_hz = int(self.snap_combo.currentData() if self.snap_combo.currentData() is not None else -1)

            cmap_k = str(cfg.get("wf_cmap", "CLASSIC")).upper()
            idx_cm = self.wf_cmap_combo.findData(cmap_k)
            if idx_cm >= 0:
                self.wf_cmap_combo.setCurrentIndex(idx_cm)
            self._on_wf_cmap_changed()

            wf_off = int(max(-15, min(15, int(cfg.get("wf_offset_db", -2)))))
            wf_rng = int(max(15, min(55, int(cfg.get("wf_range_db", 28)))))
            self.wf_off_slider.setValue(wf_off)
            self.wf_rng_slider.setValue(wf_rng)
            self._wf_offset_db = float(wf_off)
            self._wf_range_db = float(wf_rng)
            self.wf_scale.set_levels(self._last_floor_db + self._wf_offset_db, self._last_floor_db + self._wf_offset_db + self._wf_range_db)

            spec_mn = int(cfg.get("spec_min_db", -88))
            spec_mx = int(cfg.get("spec_max_db", -14))
            half_span = (self._saved_radio_sr * 0.5) / 1e6
            self.spec_plot.setXRange(f_mhz - half_span, f_mhz + half_span, padding=0.0)
            self.vfo_line.setPos(f_mhz)
            self.wf_vfo_line.setPos(f_mhz)
            bw_hz = self.engine.get_current_bandwidth_hz(act_m)
            self.vfo_region.setRegion((f_mhz - bw_hz * 0.5 / 1e6, f_mhz + bw_hz * 0.5 / 1e6))
            self._apply_spec_y_range(spec_mn, spec_mx)
            self._sync_top_fav_btn(force=True)

            # 7. ADS-B Mode settings
            ag_i = int(round(max(0.0, min(49.6, float(cfg.get("adsb_gain_db", 48.0)))) * 10.0))
            self.adsb_gain_slider.setValue(ag_i)
            self.adsb_agc_chk.setChecked(bool(cfg.get("adsb_agc", False)))
            self._on_adsb_gain_changed()

            idx_ms = self.adsb_map_style_combo.findData(str(cfg.get("adsb_map_style", "AMAP_DARK")))
            if idx_ms >= 0:
                self.adsb_map_style_combo.setCurrentIndex(idx_ms)
            self.chk_map_rings.setChecked(bool(cfg.get("adsb_show_rings", True)))
            self.chk_map_trails.setChecked(bool(cfg.get("adsb_show_trails", True)))
            self.chk_map_labels.setChecked(bool(cfg.get("adsb_show_labels", True)))
            self.chk_map_airports.setChecked(bool(cfg.get("adsb_show_airports", True)))
            self.chk_map_follow.setChecked(bool(cfg.get("adsb_follow_selected", False)))

            h_lat = max(-85.0, min(85.0, float(cfg.get("adsb_home_lat", 39.9042))))
            h_lon = max(-180.0, min(180.0, float(cfg.get("adsb_home_lon", 116.4074))))
            self.adsb_home_lat.setValue(h_lat)
            self.adsb_home_lon.setValue(h_lon)
            self.adsb_map.set_home(h_lat, h_lon, recenter=True)
            self.adsb_map.set_zoom(int(cfg.get("adsb_map_zoom", 9)))
            self._on_adsb_map_options_changed()

            age_v = float(cfg.get("adsb_max_age_sec", 300.0))
            idx_age = self.adsb_age_combo.findData(age_v)
            if idx_age >= 0:
                self.adsb_age_combo.setCurrentIndex(idx_age)
            self.chk_adsb_pos_only.setChecked(bool(cfg.get("adsb_pos_only", False)))

            # 8. Restore last active App Mode (RADIO or ADSB)
            saved_app_mode = str(cfg.get("app_mode", "RADIO")).upper()
            if saved_app_mode == "ADSB":
                self._switch_app_mode("ADSB")
        finally:
            self._loading_settings = False

    def _connect_settings_autosave(self):
        """Schedule a debounced settings save whenever any receiver, display, or ADS-B option changes."""
        s = self._schedule_save_settings
        self.menu_btn.clicked.connect(s)
        self.btn_mode_radio.clicked.connect(s)
        self.btn_mode_adsb.clicked.connect(s)
        self.freq_widget.frequencyChanged.connect(s)
        self.mute_btn.clicked.connect(s)
        self.vol_slider.valueChanged.connect(s)
        self.audio_dev_combo.currentIndexChanged.connect(s)
        self.rate_slider.valueChanged.connect(s)
        self.gain_slider.valueChanged.connect(s)
        self.agc_chk.stateChanged.connect(s)
        self.ppm_spin.valueChanged.connect(s)
        for b in self.mode_btns.values():
            b.clicked.connect(s)
        self.bw_slider.valueChanged.connect(s)
        self.bw_reset_btn.clicked.connect(s)
        self.sq_slider.valueChanged.connect(s)
        self.bfo_slider.valueChanged.connect(s)
        self.dnr_combo.currentIndexChanged.connect(s)
        self.deemp_combo.currentIndexChanged.connect(s)
        self.chk_audio_hp.stateChanged.connect(s)
        self.chk_audio_lp.stateChanged.connect(s)
        self.chk_if_nb.stateChanged.connect(s)
        self.scan_combo.currentIndexChanged.connect(s)
        self.scan_lo.valueChanged.connect(s)
        self.scan_hi.valueChanged.connect(s)
        self.spur_chk.stateChanged.connect(s)
        self.bl_btn.clicked.connect(s)
        self.rec_format_combo.currentIndexChanged.connect(s)
        self.auto_rec_btn.clicked.connect(s)
        self.bg_rec_btn.clicked.connect(s)
        self.bp_chk.stateChanged.connect(s)
        self.bm_chk.stateChanged.connect(s)
        self.max_hold_chk.stateChanged.connect(s)
        self.snap_combo.currentIndexChanged.connect(s)
        self.fft_smooth_slider.valueChanged.connect(s)
        self.wf_cmap_combo.currentIndexChanged.connect(s)
        self.wf_off_slider.valueChanged.connect(s)
        self.wf_rng_slider.valueChanged.connect(s)
        self.adsb_gain_slider.valueChanged.connect(s)
        self.adsb_agc_chk.stateChanged.connect(s)
        self.adsb_ppm_spin.valueChanged.connect(s)
        self.adsb_map_style_combo.currentIndexChanged.connect(s)
        self.chk_map_rings.stateChanged.connect(s)
        self.chk_map_trails.stateChanged.connect(s)
        self.chk_map_labels.stateChanged.connect(s)
        self.chk_map_airports.stateChanged.connect(s)
        self.chk_map_follow.stateChanged.connect(s)
        self.btn_map_apply_home.clicked.connect(s)
        self.adsb_age_combo.currentIndexChanged.connect(s)
        self.chk_adsb_pos_only.stateChanged.connect(s)

    # =========================================================================
    # Event Handlers
    # =========================================================================

    def _start_radio_hardware(self) -> bool:
        self.engine.adsb.enabled = False
        self.engine.set_mute(self.mute_btn.isChecked())
        self._psd_smooth = None
        self._psd_max_hold = None
        self.max_hold_curve.setData([], [])

        # Offline IQ File Playback source
        if self.src_type_combo.currentData() == "FILE":
            if self._iq_file_path is None or not self._iq_file_path.exists():
                self._on_pick_iq_file(auto_start=False)
                if self._iq_file_path is None or not self._iq_file_path.exists():
                    self.start_btn.setChecked(False)
                    return False
            self.engine.iq_file.loop = self.chk_iq_loop.isChecked()
            ok, msg, info = self.engine.start_iq_file(self._iq_file_path)
            if ok:
                self._set_start_btn_running(True)
                self.btn_iq_pause.setChecked(False)
                self.btn_iq_pause.setIcon(make_icon("pause", "#D1D1D6", 12))
                sr = int(info.get("sample_rate", 1_152_000))
                nfft = SUPPORTED_RATES[sr]["nfft"] if sr in SUPPORTED_RATES else (4096 if sr >= 1_800_000 else (2048 if sr >= 600_000 else (1024 if sr >= 150_000 else 512)))
                self._wf_cols = min(self._wf_max_cols, nfft)
                self._wf_img = np.full((self._wf_rows, self._wf_cols), -85.0, dtype=np.float32)
                self._wf_u8 = np.zeros((self._wf_rows, self._wf_cols), dtype=np.uint8)
                self.status_lbl.setText(msg)
                return True
            self._set_start_btn_running(False)
            QtWidgets.QMessageBox.warning(self, "IQ 回放失败", msg)
            return False

        # Live RTL-SDR Hardware source
        vfo = self.freq_widget.frequency_hz / 1e6
        sr = self._current_sample_rate()
        self._applied_rate_idx = self.rate_slider.value()
        center = round(vfo + (0.055 if sr < 1_000_000 else 0.12), 4)
        gain = self.gain_slider.value() / 10.0
        auto_g = self.agc_chk.isChecked()
        ppm = self.ppm_spin.value()
        ok, msg = self.engine.start(center, vfo, sr, gain, ppm)
        if ok:
            if auto_g:
                self.engine.set_gain(gain, auto=True)
            self._set_start_btn_running(True)
            nfft = SUPPORTED_RATES[sr]["nfft"]
            self._wf_cols = min(self._wf_max_cols, nfft)
            self._wf_img = np.full((self._wf_rows, self._wf_cols), -85.0, dtype=np.float32)
            self._wf_u8 = np.zeros((self._wf_rows, self._wf_cols), dtype=np.uint8)
            self.status_lbl.setText(msg)
            return True
        self._set_start_btn_running(False)
        QtWidgets.QMessageBox.warning(self, "启动失败", msg)
        return False

    def _on_source_type_changed(self):
        is_file = (self.src_type_combo.currentData() == "FILE")
        self.rtlsdr_src_box.setVisible(not is_file)
        self.iq_file_box.setVisible(is_file)
        if self.engine.is_running and not self._loading_settings:
            self.engine.stop()
            self._set_start_btn_running(False)
            self.status_lbl.setText("已切换信号源")

    def _on_pick_iq_file(self, auto_start: bool = True):
        from core.recorder import RECORD_BASE

        start_dir = str(self._iq_file_path.parent if self._iq_file_path and self._iq_file_path.parent.exists() else RECORD_BASE)
        path_s, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择离线 IQ 源数据文件",
            start_dir,
            "IQ 源数据 (*.cu8 *.cf32 *.fc32 *.raw);;RTL-SDR 原始数据 (*.cu8);;信道复数 IQ (*.cf32 *.fc32)",
        )
        if not path_s:
            return
        self._load_iq_file_selection(Path(path_s), auto_start=auto_start)

    def _load_iq_file_selection(self, path: Path, auto_start: bool = True):
        p = Path(path)
        info = inspect_iq_file(p)
        self._iq_file_path = p
        sr = info["sample_rate"]
        sr_s = f"{sr / 1e6:.3f} MS/s" if sr >= 1_000_000 else f"{sr / 1000.0:.1f} kS/s"
        dtype_s = "cf32" if info["is_cf32"] else "cu8"
        self.lbl_iq_file_info.setText(
            f"{p.name}\n{info['center_mhz']:.4f} MHz · {sr_s} · {dtype_s} · {info['dur_s']:.1f}s"
        )
        self.lbl_iq_file_info.setStyleSheet("border: none; color: #66e5ff; font-size: 11px;")
        tot_m, tot_s = divmod(int(info["dur_s"]), 60)
        self.lbl_iq_time.setText(f"00:00 / {tot_m:02d}:{tot_s:02d}")
        self.iq_seek_slider.setValue(0)
        if auto_start and self.engine.is_running and self.src_type_combo.currentData() == "FILE":
            self._start_radio_hardware()

    def _on_iq_pause_toggled(self, checked: bool):
        self.engine.iq_file.paused = bool(checked)
        self.btn_iq_pause.setIcon(make_icon("play" if checked else "pause", "#D1D1D6", 12))

    def _on_iq_seek_released(self):
        self._iq_seeking = False
        ratio = self.iq_seek_slider.value() / 1000.0
        self.engine.iq_file.seek_ratio(ratio)

    def _on_audio_dev_changed(self):
        dev_id = self.audio_dev_combo.currentData()
        if dev_id is None:
            return
        ok = self.engine.set_audio_device(int(dev_id))
        if not self._loading_settings:
            self.status_lbl.setText(
                f"音频输出已切换为: {self.audio_dev_combo.currentText()}" if ok else "切换音频输出设备失败"
            )

    def _on_audio_filters_changed(self):
        dnr_lvl = int(self.dnr_combo.currentData() or 0)
        deemp = str(self.deemp_combo.currentData() or "50us")
        hp = self.chk_audio_hp.isChecked()
        lp = self.chk_audio_lp.isChecked()
        nb = self.chk_if_nb.isChecked()
        self.engine.set_deemp_mode(deemp)
        self.engine.set_audio_filters(hp=hp, lp=lp, dnr_level=dnr_lvl, if_nb=nb)
        if not self._loading_settings:
            dnr_txt = self.dnr_combo.currentText()
            self.status_lbl.setText(
                f"音频滤波已更新: 降噪={dnr_txt} · 去加重={deemp} · 高通={'开' if hp else '关'} · 低通={'开' if lp else '关'} · NB={'开' if nb else '关'}"
            )

    def _start_adsb_hardware(self) -> bool:
        """Start or reconfigure RTL-SDR strictly for 1090.000 MHz @ 2.400 MS/s ADS-B reception."""
        gain = self.adsb_gain_slider.value() / 10.0
        auto_g = self.adsb_agc_chk.isChecked()
        ppm = self.adsb_ppm_spin.value()
        self.engine.adsb.enabled = True
        self.engine.set_mute(True)

        if self.engine.is_running and self.engine.sample_rate == 2_400_000:
            self.engine.set_center_freq(1090.0)
            self.engine.tune_vfo(1090.0, recenter_if_outside=False)
            self.engine.set_gain(gain, auto=auto_g)
            self.engine.set_ppm(ppm)
            self._set_start_btn_running(True)
            self.status_lbl.setText("ADS-B 运行中 | 1090.000 MHz · 2.400 MS/s")
            self._refresh_adsb_table(force=True)
            return True

        if self.engine.is_running:
            self.engine.stop()

        ok, msg = self.engine.start(1090.0, 1090.0, 2_400_000, gain, ppm)
        if ok:
            if auto_g:
                self.engine.set_gain(gain, auto=True)
            self.engine.set_center_freq(1090.0)
            self.engine.tune_vfo(1090.0, recenter_if_outside=False)
            self._set_start_btn_running(True)
            self.status_lbl.setText("ADS-B 运行中 | 1090.000 MHz · 2.400 MS/s")
            self._refresh_adsb_table(force=True)
            return True

        self._set_start_btn_running(False)
        QtWidgets.QMessageBox.warning(self, "ADS-B 启动失败", msg)
        return False

    def _switch_app_mode(self, mode: str):
        """Switch top-level software mode between RADIO (general SDR) and ADSB (1090 MHz aviation radar)."""
        if mode not in ("RADIO", "ADSB") or mode == self._app_mode:
            return
        was_running = self.engine.is_running

        if mode == "ADSB":
            self._saved_radio_vfo_hz = self.freq_widget.frequency_hz
            self._saved_radio_sr = self._current_sample_rate()
            self._saved_radio_muted = self.mute_btn.isChecked()
            self._saved_radio_gain = self.gain_slider.value() / 10.0
            self._saved_radio_agc = self.agc_chk.isChecked()

            if self.scan_combo.currentData() != "OFF":
                self.scan_combo.setCurrentIndex(0)
            self.engine.recorder.flush_vfo()

            self._app_mode = "ADSB"
            self.btn_mode_adsb.setChecked(True)
            self.top_stack.setCurrentIndex(1)
            self.left_stack.setCurrentIndex(1)
            self.right_stack.setCurrentIndex(1)
            self.setWindowTitle("OmniSDR — ADS-B")

            self.engine.adsb.enabled = True
            self.engine.set_mute(True)

            if was_running:
                self._start_adsb_hardware()
            else:
                self.status_lbl.setText("ADS-B 就绪")
                self._refresh_adsb_table(force=True)
        else:
            self._app_mode = "RADIO"
            self.btn_mode_radio.setChecked(True)
            self.engine.adsb.enabled = False
            self.top_stack.setCurrentIndex(0)
            self.left_stack.setCurrentIndex(0)
            self.right_stack.setCurrentIndex(0)
            self.setWindowTitle("OmniSDR")

            self._updating_ui = True
            self.freq_widget.set_frequency_hz(self._saved_radio_vfo_hz, emit_signal=False)
            self._updating_ui = False
            self.engine.set_mute(self._saved_radio_muted)
            vfo_mhz = self._saved_radio_vfo_hz / 1e6
            self.lbl_band_usage.setText(f"波段: {describe_freq_band(vfo_mhz)}")

            if was_running:
                self.engine.stop()
                self._start_radio_hardware()
            else:
                sr = self._current_sample_rate()
                half = (sr * 0.5) / 1e6
                self.spec_plot.setXRange(vfo_mhz - half, vfo_mhz + half, padding=0.0)
                self.vfo_line.setPos(vfo_mhz)
                self.wf_vfo_line.setPos(vfo_mhz)
                self._refresh_overlays()
                self.status_lbl.setText("就绪")

    def _on_toggle_start(self, checked: bool):
        if checked:
            if self._app_mode == "ADSB":
                self._start_adsb_hardware()
            else:
                self._start_radio_hardware()
        else:
            self.engine.stop()
            self._set_start_btn_running(False)
            if self._app_mode == "ADSB":
                self._refresh_adsb_table(force=True)
                self.status_lbl.setText("ADS-B 已停止")
            else:
                self.status_lbl.setText("已停止")

    def _on_radio_ppm_changed(self, val: int):
        self.adsb_ppm_spin.blockSignals(True)
        self.adsb_ppm_spin.setValue(val)
        self.adsb_ppm_spin.blockSignals(False)
        self.engine.set_ppm(val)

    def _on_adsb_ppm_changed(self, val: int):
        self.ppm_spin.blockSignals(True)
        self.ppm_spin.setValue(val)
        self.ppm_spin.blockSignals(False)
        self.engine.set_ppm(val)

    def _on_adsb_gain_changed(self):
        val = self.adsb_gain_slider.value() / 10.0
        auto = self.adsb_agc_chk.isChecked()
        self.adsb_gain_lbl.setText("AGC" if auto else f"{val:.1f} dB")
        if self._app_mode == "ADSB" and self.engine.is_running:
            self.engine.set_gain(val, auto=auto)

    def _on_adsb_map_options_changed(self):
        style = self.adsb_map_style_combo.currentData() or "AMAP_DARK"
        if self.adsb_map.map_style != style:
            self.adsb_map.set_map_style(style)
        self.adsb_map.show_rings = self.chk_map_rings.isChecked()
        self.adsb_map.show_trails = self.chk_map_trails.isChecked()
        self.adsb_map.show_labels = self.chk_map_labels.isChecked()
        self.adsb_map.show_airports = self.chk_map_airports.isChecked()
        self.adsb_map.follow_selected = self.chk_map_follow.isChecked()
        self.adsb_map.update()

    def _on_adsb_apply_home(self):
        lat = self.adsb_home_lat.value()
        lon = self.adsb_home_lon.value()
        self.adsb_map.set_home(lat, lon, recenter=True)
        self._refresh_adsb_table(force=True)
        self.status_lbl.setText(f"已更新接收站参考坐标: {lat:.4f}°, {lon:.4f}°")

    def _on_adsb_map_clicked(self, icao: str):
        self._adsb_selected_icao = icao
        for row in range(self.adsb_table.rowCount()):
            it = self.adsb_table.item(row, 0)
            if it and it.text().strip() == icao:
                self.adsb_table.selectRow(row)
                self.adsb_table.scrollToItem(it, QtWidgets.QAbstractItemView.PositionAtCenter)
                break
        self._update_adsb_detail_card()

    def _on_freq_widget_changed(self, hz: int):
        if self._updating_ui:
            return
        f_mhz = hz / 1e6
        self.engine.tune_vfo(f_mhz, recenter_if_outside=True)
        self.lbl_band_usage.setText(f"波段: {describe_freq_band(f_mhz)}")
        self._sync_top_fav_btn()
        if not self.engine.is_running:
            sr = self._current_sample_rate()
            half = (sr * 0.5) / 1e6
            self.spec_plot.setXRange(f_mhz - half, f_mhz + half, padding=0.0)
            self.vfo_line.setPos(f_mhz)
            self.wf_vfo_line.setPos(f_mhz)
            self._refresh_overlays()

    def _sync_bw_controls(self, act_mode: str, bw_hz: float):
        """Sync bandwidth slider range, value, label, and reset button to the active mode."""
        prev = self._updating_ui
        self._updating_ui = True
        self._last_mode_for_bw = act_mode
        if act_mode == "DMR":
            self.bw_slider.setEnabled(False)
            self.bw_reset_btn.setEnabled(False)
            self.bw_slider.setRange(125, 125)
            self.bw_slider.setValue(125)
            self.bw_lbl.setText("12.5 kHz")
        else:
            self.bw_slider.setEnabled(True)
            self.bw_reset_btn.setEnabled(True)
            if act_mode == "WFM":
                self.bw_slider.setRange(400, 2200)   # 40.0 - 220.0 kHz
            elif act_mode in ("USB", "LSB"):
                self.bw_slider.setRange(10, 40)      # 1.0 - 4.0 kHz
            elif act_mode == "CW":
                self.bw_slider.setRange(2, 30)       # 0.2 - 3.0 kHz
            elif act_mode == "AM":
                self.bw_slider.setRange(40, 200)     # 4.0 - 20.0 kHz
            else:  # NFM
                self.bw_slider.setRange(50, 800)     # 5.0 - 80.0 kHz
            self.bw_slider.setValue(int(round(bw_hz / 100.0)))
            self.bw_lbl.setText(f"{bw_hz / 1000.0:.1f} kHz")
        self._updating_ui = prev

    def _on_bw_changed(self, val: int):
        if self._updating_ui:
            return
        bw_hz = val * 100.0
        self.bw_lbl.setText(f"{bw_hz / 1000.0:.1f} kHz")
        self.engine.set_current_bandwidth_hz(bw_hz)
        vfo = self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)
        half_bw_mhz = (bw_hz * 0.5) / 1e6
        self.vfo_region.setRegion((vfo - half_bw_mhz, vfo + half_bw_mhz))
        self._refresh_overlays()

    def _on_bw_reset(self):
        act_mode = self.engine.active_mode
        default_bw = self.engine.reset_current_bandwidth_hz(act_mode)
        self._sync_bw_controls(act_mode, default_bw)
        vfo = self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)
        half_bw_mhz = (default_bw * 0.5) / 1e6
        self.vfo_region.setRegion((vfo - half_bw_mhz, vfo + half_bw_mhz))
        self._refresh_overlays()
        self.status_lbl.setText(f"{act_mode} 解调带宽已恢复默认: {default_bw / 1000.0:.1f} kHz")

    def _on_toggle_bandplan(self, state: int):
        self._show_bandplan = (state == QtCore.Qt.Checked)
        self._last_bp_key = None
        self._refresh_overlays()

    def _on_toggle_bookmarks(self, state: int):
        self._show_bookmarks = (state == QtCore.Qt.Checked)
        self._last_bp_key = None
        self._refresh_overlays()

    def _on_toggle_max_hold(self, state: int):
        self._max_hold_enabled = (state == QtCore.Qt.Checked)
        self.max_hold_curve.setVisible(self._max_hold_enabled)
        if not self._max_hold_enabled:
            self._psd_max_hold = None
            self.max_hold_curve.setData([], [])

    def _on_clear_max_hold(self):
        self._psd_max_hold = None
        self.max_hold_curve.setData([], [])
        self.status_lbl.setText("已清空频谱峰值保持包络线")

    def _on_snap_changed(self):
        v = self.snap_combo.currentData()
        self._snap_hz = int(v) if v is not None else -1

    def _on_fft_smooth_changed(self, val: int):
        self._fft_smooth_alpha = max(0.0, min(0.85, val / 100.0))
        self.fft_smooth_lbl.setText(f"{val}%")

    def _on_wf_cmap_changed(self):
        key = str(self.wf_cmap_combo.currentData() or "CLASSIC")
        if key not in WF_COLORMAPS:
            key = "CLASSIC"
        self._wf_cmap_key = key
        _, pos, cols = WF_COLORMAPS[key]
        cmap = pg.ColorMap(pos, cols)
        self.wf_item.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self.wf_scale.set_colormap(pos, cols)

    def _on_wf_levels_changed(self):
        self._wf_offset_db = float(self.wf_off_slider.value())
        self._wf_range_db = float(self.wf_rng_slider.value())
        lo = self._last_floor_db + self._wf_offset_db
        hi = lo + max(1.0, self._wf_range_db)
        self.wf_scale.set_levels(lo, hi)
        scale = 255.0 / (hi - lo)
        self._wf_u8 = np.clip((self._wf_img - lo) * scale, 0.0, 255.0).astype(np.uint8)
        self._last_wf_draw_t = 0.0

    @staticmethod
    def _downsample_psd_peak(freqs: np.ndarray, psd: np.ndarray, max_cols: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Peak-preserving horizontal decimation so 2048/4096 FFTs render ~4-10x faster with zero narrowband peak loss."""
        n = len(psd)
        if n <= max_cols:
            return freqs, psd
        stride = max(1, n // max_cols)
        m = n // stride
        trimmed = m * stride
        f_ds = freqs[:trimmed].reshape(m, stride).mean(axis=1)
        p_ds = psd[:trimmed].reshape(m, stride).max(axis=1)
        return f_ds, p_ds

    def _snap_freq_mhz(self, f_mhz: float) -> float:
        """Snap a clicked/dragged spectrum frequency to the selected channel raster."""
        step_hz = self._snap_hz
        if step_hz == 0:
            return round(f_mhz, 5)
        if step_hz < 0:
            # Auto snap interval based on active demodulation mode
            m = self.engine.active_mode
            if m == "WFM":
                step_hz = 100_000
            elif m in ("DMR", "NFM"):
                step_hz = 6_250
            elif m == "AM":
                step_hz = 5_000
            elif m in ("USB", "LSB"):
                step_hz = 100
            else:  # CW
                step_hz = 100
        step_mhz = step_hz / 1e6
        return round(round(f_mhz / step_mhz) * step_mhz, 5)

    def _on_rate_slider_changed(self, idx: int):
        idx = max(0, min(len(self._rate_values) - 1, int(idx)))
        sr = self._rate_values[idx]
        self.rate_lbl.setText(SUPPORTED_RATES[sr]["label"])
        if self._loading_settings:
            self._applied_rate_idx = idx
            return
        if not self.engine.is_running:
            self._applied_rate_idx = idx
            f_mhz = self.freq_widget.frequency_hz / 1e6
            half = (sr * 0.5) / 1e6
            self.spec_plot.setXRange(f_mhz - half, f_mhz + half, padding=0.0)
            self._refresh_overlays()
            return
        # If user clicked directly on track (not dragging), apply immediately; otherwise wait for sliderReleased
        if not self.rate_slider.isSliderDown():
            self._apply_rate_slider_change()

    def _on_rate_slider_released(self):
        if self._loading_settings:
            return
        self._apply_rate_slider_change()

    def _apply_rate_slider_change(self):
        idx = max(0, min(len(self._rate_values) - 1, int(self.rate_slider.value())))
        if idx == self._applied_rate_idx:
            return
        self._applied_rate_idx = idx
        if self.engine.is_running and self._app_mode == "RADIO":
            self.engine.stop()
            self._on_toggle_start(True)

    def _on_gain_changed(self):
        val = self.gain_slider.value() / 10.0
        auto = self.agc_chk.isChecked()
        self.gain_lbl.setText("AGC" if auto else f"{val:.1f} dB")
        self.engine.set_gain(val, auto=auto)

    def _on_mode_clicked(self, mode: str):
        self.engine.set_mode(mode)
        act_mode = self.engine.active_mode
        bw_hz = self.engine.get_current_bandwidth_hz(act_mode)
        self._sync_bw_controls(act_mode, bw_hz)
        vfo = self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)
        half_bw_mhz = (bw_hz * 0.5) / 1e6
        self.vfo_region.setRegion((vfo - half_bw_mhz, vfo + half_bw_mhz))
        self._refresh_overlays()

    def _on_squelch_changed(self, val: int):
        sq = val / 10.0
        self.sq_lbl.setText(f"+{sq:.1f} dB")
        self.engine.squelch_snr_db = sq

    def _on_toggle_mute(self, checked: bool):
        self.mute_btn.setIcon(make_icon("volume_mute" if checked else "volume", "#FF6961" if checked else "#D1D1D6", 15))
        self.engine.set_mute(checked)

    def _on_bfo_changed(self, val: int):
        self.bfo_lbl.setText(f"{val} Hz")
        self.engine.set_cw_bfo(float(val))

    def _on_rec_format_changed(self):
        fmt = self.rec_format_combo.currentData() or "AUDIO"
        self.engine.recorder.set_record_format(fmt)
        self.status_lbl.setText(f"录制格式已切换为: {self.rec_format_combo.currentText()}")

    def _on_rec_flags_changed(self):
        self.engine.recorder.auto_trigger_enabled = self.auto_rec_btn.isChecked()
        self.engine.recorder.manual_rec_enabled = self.man_rec_btn.isChecked()
        self.engine.recorder.bg_multi_enabled = self.bg_rec_btn.isChecked()
        if not (self.auto_rec_btn.isChecked() or self.man_rec_btn.isChecked()):
            self.engine.recorder.flush_vfo()

    def _on_scan_mode_changed(self):
        mode = self.scan_combo.currentData()
        self.engine.scanner.set_mode(mode, self.scan_lo.value(), self.scan_hi.value())
        if mode == "FAVORITES" and not self.engine.scanner.get_favorites():
            self.scan_tabs.setCurrentIndex(2)
            self.lbl_scan_status.setText("收藏列表为空")
            self.status_lbl.setText("收藏列表为空")

    def _on_scan_tab_changed(self, idx: int):
        if idx == 1:
            self._refresh_hm_rank_table()
        elif idx == 2:
            self._refresh_favorites_table()

    def _current_vfo_mhz(self) -> float:
        return self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)

    def _sync_top_fav_btn(self, force: bool = False):
        f_mhz = self._current_vfo_mhz()
        is_fav = self.engine.scanner.has_favorite(f_mhz)
        if not force and is_fav == self._last_fav_star_state:
            return
        self._last_fav_star_state = is_fav
        if is_fav:
            self.top_fav_btn.setIcon(make_icon("star_filled", "#FFD60A", 15))
            self.top_fav_btn.setToolTip(f"取消收藏 {f_mhz:.4f} MHz")
        else:
            self.top_fav_btn.setIcon(make_icon("star", "#8E8E93", 15))
            self.top_fav_btn.setToolTip(f"收藏 {f_mhz:.4f} MHz")

    def _on_top_fav_clicked(self):
        f_mhz = round(self._current_vfo_mhz(), 4)
        if self.engine.scanner.has_favorite(f_mhz):
            self.engine.scanner.remove_favorites_by_freqs([f_mhz])
            self._refresh_favorites_table()
            self._sync_top_fav_btn(force=True)
            self.status_lbl.setText(f"已取消收藏 {f_mhz:.4f} MHz")
        else:
            self._add_current_freq_to_favorites(switch_tab=False)

    def _on_fav_add_current(self):
        self._add_current_freq_to_favorites(switch_tab=True)

    def _add_current_freq_to_favorites(self, switch_tab: bool = True):
        f_mhz = round(self._current_vfo_mhz(), 4)
        mode_to_save = self.engine.mode_req if self.engine.mode_req != "AUTO" else self.engine.active_mode
        if mode_to_save not in ("WFM", "NFM", "AM", "CW", "DMR"):
            mode_to_save = "AUTO"
        band_lbl = describe_freq_band(f_mhz)
        is_new, ch = self.engine.scanner.add_favorite(f_mhz, mode=mode_to_save, label=band_lbl)
        if switch_tab:
            self.scan_tabs.setCurrentIndex(2)
        self._refresh_favorites_table()
        self._sync_top_fav_btn(force=True)
        verb = "已收藏频率" if is_new else "已更新收藏"
        self.status_lbl.setText(f"{verb}: {ch.freq_mhz:.4f} MHz ({ch.mode}) — {ch.label}")

    def _refresh_favorites_table(self):
        # Preserve checked frequencies across table rebuilds
        checked_freqs = []
        for r in range(self.fav_table.rowCount()):
            it = self.fav_table.item(r, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                fv = it.data(QtCore.Qt.UserRole)
                if fv is not None:
                    checked_freqs.append(float(fv))

        favs = self.engine.scanner.get_favorites()
        self.scan_tabs.setTabText(2, f"收藏 ({len(favs)})" if favs else "收藏")

        self._updating_fav_checks = True
        try:
            self.fav_table.setRowCount(len(favs))
            for i, ch in enumerate(favs):
                was_chk = any(abs(ch.freq_mhz - cf) <= 0.0005 for cf in checked_freqs)
                it_chk = QtWidgets.QTableWidgetItem("")
                it_chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                it_chk.setCheckState(QtCore.Qt.Checked if was_chk else QtCore.Qt.Unchecked)
                it_chk.setData(QtCore.Qt.UserRole, ch.freq_mhz)
                it_chk.setData(QtCore.Qt.UserRole + 1, ch.mode)

                it_f = QtWidgets.QTableWidgetItem(f"{ch.freq_mhz:.4f}")
                it_f.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                it_f.setForeground(QtGui.QBrush(QtGui.QColor("#66e5ff")))

                it_m = QtWidgets.QTableWidgetItem(ch.mode)
                it_m.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                it_m.setForeground(QtGui.QBrush(QtGui.QColor("#fff8a4")))

                it_lbl = QtWidgets.QTableWidgetItem(ch.label)
                it_lbl.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEditable)
                it_lbl.setToolTip(f"{ch.freq_mhz:.4f} MHz ({ch.mode})\n{ch.label}\n双击可修改备注")

                self.fav_table.setItem(i, 0, it_chk)
                self.fav_table.setItem(i, 1, it_f)
                self.fav_table.setItem(i, 2, it_m)
                self.fav_table.setItem(i, 3, it_lbl)
        finally:
            self._updating_fav_checks = False
        self._update_fav_selection_summary()
        self._last_bp_key = None
        if hasattr(self, "spec_vb"):
            self._refresh_overlays()

    def _update_fav_selection_summary(self):
        total = self.fav_table.rowCount()
        checked = 0
        for r in range(total):
            it = self.fav_table.item(r, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                checked += 1
        self.btn_fav_del.setText(f"删除 ({checked})" if checked > 0 else "删除")
        self.fav_select_all_chk.blockSignals(True)
        self.fav_select_all_chk.setChecked(total > 0 and checked == total)
        self.fav_select_all_chk.blockSignals(False)

    def _on_fav_select_all_clicked(self, checked: bool):
        total = self.fav_table.rowCount()
        if total == 0:
            self.fav_select_all_chk.blockSignals(True)
            self.fav_select_all_chk.setChecked(False)
            self.fav_select_all_chk.blockSignals(False)
            return
        state = QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked
        self._updating_fav_checks = True
        try:
            for r in range(total):
                it = self.fav_table.item(r, 0)
                if it is not None:
                    it.setCheckState(state)
        finally:
            self._updating_fav_checks = False
        self._update_fav_selection_summary()
        self._last_bp_key = None
        if hasattr(self, "spec_vb"):
            self._refresh_overlays()

    def _on_fav_item_changed(self, item: QtWidgets.QTableWidgetItem):
        if self._updating_fav_checks:
            return
        if item.column() == 0:
            self._update_fav_selection_summary()
        elif item.column() == 3:
            it0 = self.fav_table.item(item.row(), 0)
            if it0 is not None and it0.data(QtCore.Qt.UserRole) is not None:
                f_mhz = float(it0.data(QtCore.Qt.UserRole))
                self.engine.scanner.update_favorite_label(f_mhz, item.text())
                self.status_lbl.setText(f"已更新 {f_mhz:.4f} MHz 收藏备注")

    def _on_fav_cell_clicked(self, row: int, col: int):
        if col == 0:
            return
        it0 = self.fav_table.item(row, 0)
        if it0 is None or it0.data(QtCore.Qt.UserRole) is None:
            return
        f_mhz = float(it0.data(QtCore.Qt.UserRole))
        saved_mode = str(it0.data(QtCore.Qt.UserRole + 1) or "AUTO")
        if saved_mode in self.mode_btns:
            self.mode_btns[saved_mode].setChecked(True)
            self._on_mode_clicked(saved_mode)
        self._tune_from_heatmap(f_mhz, "收藏列表")
        self._sync_top_fav_btn(force=True)

    def _on_fav_cell_double_clicked(self, row: int, col: int):
        if col == 3:
            it = self.fav_table.item(row, 3)
            if it is not None:
                self.fav_table.editItem(it)

    def _on_fav_batch_delete(self):
        freqs_to_del: list[float] = []
        for r in range(self.fav_table.rowCount()):
            it = self.fav_table.item(r, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                fv = it.data(QtCore.Qt.UserRole)
                if fv is not None:
                    freqs_to_del.append(float(fv))
        if not freqs_to_del:
            QtWidgets.QMessageBox.information(
                self,
                "提示",
                "请先勾选要删除的收藏频率（可点击「全选」一键全选后批量删除）。",
            )
            return
        removed = self.engine.scanner.remove_favorites_by_freqs(freqs_to_del)
        self._refresh_favorites_table()
        self._sync_top_fav_btn(force=True)
        self.status_lbl.setText(f"已批量删除 {removed} 个收藏频率")

    def _on_blacklist_current(self):
        f = self.engine.vfo_mhz
        self.engine.scanner.add_blacklist(f)
        self.engine.scanner.force_resume()
        self.status_lbl.setText(f"已拉黑 {f:.4f} MHz（共 {len(self.engine.scanner.blacklist_mhz)} 个）")

    def _on_clear_blacklist(self):
        self.engine.scanner.clear_blacklist()
        self._schedule_save_settings()
        self.status_lbl.setText("已清空扫频黑名单")

    def _on_vfo_line_dragged(self):
        if self._updating_ui:
            return
        x = self._snap_freq_mhz(float(self.vfo_line.value()))
        self.engine.tune_vfo(x, recenter_if_outside=False)
        self._schedule_save_settings()

    def _on_spec_freq_clicked(self, f: float):
        if 24.0 <= f <= 1764.0:
            sf = self._snap_freq_mhz(f)
            self.engine.tune_vfo(sf, recenter_if_outside=False)
            if not self.engine.is_running:
                self._updating_ui = True
                self.freq_widget.set_frequency_hz(int(round(sf * 1e6)), emit_signal=False)
                self.vfo_line.setPos(sf)
                self.wf_vfo_line.setPos(sf)
                bw_hz = self.engine.get_current_bandwidth_hz(self.engine.active_mode)
                self.vfo_region.setRegion((sf - bw_hz * 0.5 / 1e6, sf + bw_hz * 0.5 / 1e6))
                self._updating_ui = False
                self._sync_top_fav_btn()
                self._refresh_overlays()
            self._schedule_save_settings()

    def _refresh_overlays(self):
        """Update SDR++-style top Band Plan ribbon and VFO live bandwidth badge on spectrum."""
        xr, yr = self.spec_vb.viewRange()
        f_lo, f_hi = float(xr[0]), float(xr[1])
        y_lo, y_hi = float(yr[0]), float(yr[1])
        y_span = max(y_hi - y_lo, 1.0)
        x_span = max(f_hi - f_lo, 0.01)

        # 1. Update live VFO bandwidth badge pinned right below the top bandplan ribbon
        vfo = self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)
        mode = self.engine.active_mode
        bw_hz = self.engine.get_current_bandwidth_hz(mode)
        bw_str = f"{bw_hz / 1000.0:.1f} kHz" if bw_hz >= 1000.0 else f"{bw_hz:.0f} Hz"
        extra_txt = ""
        badge_border = (255, 255, 255, 36)
        if mode == "DMR":
            dt = self.engine.dmr.get_telemetry()
            if dt["sync"] or dt["cc"] >= 0:
                cc_s = f"CC{dt['cc']}" if dt["cc"] >= 0 else "CC-"
                if dt["enc_status"] == "encrypted":
                    enc_s = "已加密"
                    badge_border = (255, 69, 58, 180)
                elif dt["enc_status"] == "clear":
                    enc_s = "明文"
                    badge_border = (48, 209, 88, 170)
                elif dt["enc_status"] == "detecting":
                    enc_s = "检测中"
                    badge_border = (255, 159, 10, 170)
                else:
                    enc_s = dt["frame_type"]
                extra_txt = f" · {cc_s} {dt['slot']} · {enc_s}"
        elif mode == "WFM":
            ri = self.engine.wfm.rds.get_info()
            if ri["synced"] or ri["ps"] or ri["pi"]:
                tag = ri["ps"] or f"PI:{ri['pi']}"
                extra_txt = f" · RDS {tag}"
                badge_border = (48, 209, 88, 170)
            elif ri["carrier_detected"]:
                extra_txt = " · RDS 57kHz"
        self.bw_badge.border = pg.mkPen(*badge_border, width=1.0)
        self.bw_badge.setText(f"{vfo:.4f} MHz · {mode} · {bw_str}{extra_txt}")
        # Keep badge inside visible X edges
        bx = min(max(vfo, f_lo + 0.14 * x_span), f_hi - 0.14 * x_span)
        by = y_hi - (0.095 * y_span if self._show_bandplan else 0.02 * y_span)
        self.bw_badge.setPos(bx, by)

        # 2. Update top Band Plan ribbon + Favorite Bookmarks overlay on spec_plot
        favs = self.engine.scanner.get_favorites() if self._show_bookmarks else []
        fav_sig = tuple((round(c.freq_mhz, 4), c.label) for c in favs if f_lo <= c.freq_mhz <= f_hi)
        bp_key = (self._show_bandplan, self._show_bookmarks, fav_sig, round(f_lo, 3), round(f_hi, 3), round(y_lo, 1), round(y_hi, 1))
        if bp_key == self._last_bp_key:
            return
        self._last_bp_key = bp_key

        # Clear old ribbon items & bookmark items
        for rect_it, txt_it in self._band_items:
            self.spec_plot.removeItem(rect_it)
            self.spec_plot.removeItem(txt_it)
        self._band_items.clear()

        for ln_it, tag_it in self._bookmark_items:
            self.spec_plot.removeItem(ln_it)
            self.spec_plot.removeItem(tag_it)
        self._bookmark_items.clear()

        ribbon_h = y_span * 0.075
        ribbon_y = y_hi - ribbon_h
        if self._show_bandplan:
            bands = query_visible_bands(f_lo, f_hi)
            for b in bands:
                x0 = max(f_lo, b.start_mhz)
                x1 = min(f_hi, b.end_mhz)
                w = x1 - x0
                if w <= 0:
                    continue
                col = CATEGORY_COLORS.get(b.category, (110, 118, 129, 80))
                bcol = CATEGORY_BORDER.get(b.category, (160, 170, 182, 160))
                rect_it = QtWidgets.QGraphicsRectItem(x0, ribbon_y, w, ribbon_h)
                rect_it.setBrush(QtGui.QBrush(QtGui.QColor(*col)))
                rect_it.setPen(QtGui.QPen(QtGui.QColor(*bcol), 0))
                rect_it.setZValue(20)
                self.spec_plot.addItem(rect_it)

                txt_it = pg.TextItem(text=b.name, color="#f0f6fc", anchor=(0.5, 0.5))
                txt_it.setZValue(25)
                font = QtGui.QFont("Microsoft YaHei UI", 8, QtGui.QFont.Bold)
                txt_it.setFont(font)
                # Only show text label if band occupies >= 8% of current plot width (prevents text collision)
                if (w / x_span) >= 0.08:
                    txt_it.setPos(0.5 * (x0 + x1), ribbon_y + 0.5 * ribbon_h)
                else:
                    txt_it.setText("")
                self.spec_plot.addItem(txt_it)
                self._band_items.append((rect_it, txt_it))

        # 3. Draw Favorite Bookmarks inside visible frequency span
        if self._show_bookmarks and favs:
            bm_y_base = y_hi - (0.19 * y_span if self._show_bandplan else 0.12 * y_span)
            placed_bm: list[float] = []
            bm_font = make_mono_font(8, bold=False)
            for ch in favs:
                if not (f_lo <= ch.freq_mhz <= f_hi):
                    continue
                ln_it = pg.InfiniteLine(
                    angle=90,
                    pos=ch.freq_mhz,
                    pen=pg.mkPen(255, 214, 10, 95, style=QtCore.Qt.DashLine, width=0.9),
                )
                ln_it.setZValue(18)
                self.spec_plot.addItem(ln_it)

                row_slot = sum(1 for px in placed_bm if abs(px - ch.freq_mhz) < x_span * 0.11)
                placed_bm.append(ch.freq_mhz)
                lbl_short = (ch.label[:10] + "…") if len(ch.label) > 10 else ch.label
                tag_txt = f"{ch.freq_mhz:.4f}" + (f" {lbl_short}" if lbl_short else "")
                tag_it = pg.TextItem(
                    text=tag_txt,
                    color="#F5E6A3",
                    anchor=(0.5, 0.0),
                    fill=pg.mkBrush(28, 26, 20, 210),
                    border=pg.mkPen(255, 214, 10, 110, width=0.8),
                )
                tag_it.setFont(bm_font)
                tag_it.setZValue(26)
                tx = min(max(ch.freq_mhz, f_lo + 0.06 * x_span), f_hi - 0.06 * x_span)
                ty = bm_y_base - (row_slot % 3) * (y_span * 0.085)
                tag_it.setPos(tx, ty)
                self.spec_plot.addItem(tag_it)
                self._bookmark_items.append((ln_it, tag_it))

    def _on_wf_clicked(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        pt = self.wf_plot.plotItem.vb.mapSceneToView(ev.scenePos())
        f = float(pt.x())
        if 24.0 <= f <= 1764.0:
            sf = self._snap_freq_mhz(f)
            self.engine.tune_vfo(sf, recenter_if_outside=False)
            self._schedule_save_settings()

    def _on_peak_clicked(self, row: int, _col: int):
        it = self.peaks_table.item(row, 0)
        if it:
            try:
                self.engine.tune_vfo(float(it.text()), recenter_if_outside=False)
                self._schedule_save_settings()
            except ValueError:
                pass

    def _on_open_heatmap_tab(self):
        self.right_tabs.setCurrentIndex(1)
        self.scan_tabs.setCurrentIndex(1)
        self._refresh_hm_rank_table()
        self._refresh_heatmap_views(force=True)

    def _on_right_tab_changed(self, idx: int):
        if idx == 1:
            self._refresh_heatmap_views(force=True)

    def _on_adsb_clear(self):
        self.engine.adsb.reset()
        self._adsb_selected_icao = ""
        self._adsb_last_rows.clear()
        self.lbl_adsb_detail.setText(
            "<span style='color:#8b949e;'>已清空飞机列表 — 等待接收新的 1090 MHz ADS-B 报文...</span>"
        )
        self._refresh_adsb_table(force=True)
        self.status_lbl.setText("已清空 1090 ADS-B 飞机列表")

    def _on_adsb_export_csv(self):
        d = self.engine.recorder.session_dir
        d.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = d / f"adsb_1090_aircraft_{ts}.csv"
        n = self.engine.adsb.export_csv(out_p)
        self.status_lbl.setText(f"已导出 {n} 架飞机信息至 {out_p.name}")
        QtWidgets.QMessageBox.information(self, "导出成功", f"已导出 {n} 架飞机 ADS-B 解码信息到：\n{out_p}")

    def _on_adsb_row_clicked(self, row: int, _col: int):
        it = self.adsb_table.item(row, 0)
        if it:
            self._adsb_selected_icao = it.text().strip()
            self.adsb_map.set_aircraft(list(self._adsb_last_rows.values()), self._adsb_selected_icao)
            self._update_adsb_detail_card()

    def _on_adsb_row_double_clicked(self, row: int, _col: int):
        it = self.adsb_table.item(row, 0)
        if not it:
            return
        icao = it.text().strip()
        self._adsb_selected_icao = icao
        self.adsb_table.selectRow(row)
        r = self._adsb_last_rows.get(icao)
        if r and r.get("lat") is not None and r.get("lon") is not None:
            self.adsb_map.center_on(r["lat"], r["lon"], min_zoom=10)
            self.adsb_map.set_aircraft(list(self._adsb_last_rows.values()), icao)
            self.status_lbl.setText(f"地图已居中定位至飞机 {r['callsign'] or icao}")
        self._update_adsb_detail_card()

    def _update_adsb_detail_card(self):
        r = self._adsb_last_rows.get(self._adsb_selected_icao)
        if not r:
            return
        cs_s = r["callsign"] or "待解码"
        al_s = f" ({r['airline']})" if r["airline"] else ""
        cat_s = r["category"] or "待识别"
        alt_s = f"{r['alt_m']:,} m / {r['alt_ft']:,} ft ({r['alt_source']})" if r["alt_ft"] is not None else "-"
        if r["target_alt_ft"] is not None:
            alt_s += f"  [目标高度 {r['target_alt_ft']:,} ft]"
        spd_s = f"{r['speed_kmh']} km/h / {r['speed_kt']:.0f} kt ({r['speed_type']})" if r["speed_kt"] is not None else "-"
        hdg_s = f"{r['heading_deg']:.1f}° ({r['heading_cn']})" if r["heading_deg"] is not None else "-"
        if r["vrate_fpm"] is None:
            vr_s = "-"
        elif r["vrate_fpm"] > 100:
            vr_s = f"爬升 +{r['vrate_fpm']} ft/min ({r['vrate_fpm'] * 0.00508:+.1f} m/s)"
        elif r["vrate_fpm"] < -100:
            vr_s = f"下降 {r['vrate_fpm']} ft/min ({r['vrate_fpm'] * 0.00508:+.1f} m/s)"
        else:
            vr_s = "平飞 (0 ft/min)"
        dist_s = f"{r['dist_km']:.1f} km" if r.get("dist_km") is not None else "-"
        pos_s = f"{abs(r['lat']):.5f}°{'N' if r['lat'] >= 0 else 'S'}, {abs(r['lon']):.5f}°{'E' if r['lon'] >= 0 else 'W'}" if r["lat"] is not None else "等待奇偶 CPR 位置帧..."
        sq_s = r["squawk"] or "-"
        st_s = "地面滑行" if r["on_ground"] else r["emergency"]
        self.lbl_adsb_detail.setText(
            f"<div style='line-height:148%; {self._mono_css} font-size:11px;'>"
            f"<span style='color:#5AC8FA; font-weight:600;'>{r['icao']}</span> &nbsp;·&nbsp; "
            f"<span style='color:#F5E6A3; font-weight:600;'>{html.escape(cs_s)}{html.escape(al_s)}</span> &nbsp;·&nbsp; "
            f"<span style='color:#D1D1D6;'>{html.escape(r['country'])} / {html.escape(cat_s)}</span> &nbsp;·&nbsp; "
            f"<span style='color:#BF9EFF;'>{dist_s}</span><br>"
            f"<span style='color:#E5E5EA;'>高度 {alt_s} &nbsp;·&nbsp; 地速 {spd_s} &nbsp;·&nbsp; 航向 {hdg_s} &nbsp;·&nbsp; 升降 {vr_s}</span><br>"
            f"<span style='color:#98989F;'>坐标 {pos_s} &nbsp;·&nbsp; 应答机 {sq_s} &nbsp;·&nbsp; {html.escape(st_s)} &nbsp;·&nbsp; "
            f"SNR +{r['snr_db']:.1f} dB &nbsp;·&nbsp; {r['msgs']} 帧 ({r['first_seen_str']}–{r['last_seen_str']})</span><br>"
            f"<span style='color:#63636A;'>TC{r['last_tc']} RAW {r['last_raw_hex']}</span>"
            f"</div>"
        )

    def _refresh_adsb_table(self, force: bool = False):
        if not force and self._app_mode != "ADSB":
            return
        max_age = float(self.adsb_age_combo.currentData() or 300.0)
        home_lat = self.adsb_home_lat.value()
        home_lon = self.adsb_home_lon.value()
        snap = self.engine.adsb.get_snapshot(max_age_sec=max_age, home_lat=home_lat, home_lon=home_lon)
        act_n = snap["active_count"]
        pos_n = snap["positioned_count"]
        tot_n = snap["total_aircraft"]
        max_rng = snap["max_range_km"]

        # Update top header HUD + left sidebar statistics card
        if not self.engine.is_running:
            self.lbl_adsb_summary.setText(f"已记录 {tot_n} 目标" if tot_n > 0 else "未启动")
            self.lbl_adsb_summary.setStyleSheet(f"{self._mono_css} color: #8E8E93; font-size: 11px;")
            self.lbl_adsb_status_badge.setText("未启动")
            self.lbl_adsb_status_badge.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #8E8E93; "
                "padding: 4px 10px; background: #141519; border: 1px solid #2E3038; border-radius: 6px;"
            )
        elif self.engine.sample_rate < 1_950_000 or abs(self.engine.center_mhz - 1090.0) > 1.2:
            self.lbl_adsb_summary.setText("参数未锁定 1090 MHz / 2.4 MS/s")
            self.lbl_adsb_summary.setStyleSheet(f"{self._mono_css} color: #FF9F0A; font-size: 11px;")
            self.lbl_adsb_status_badge.setText("参数异常")
            self.lbl_adsb_status_badge.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #FF9F0A; "
                "padding: 4px 10px; background: rgba(255, 159, 10, 0.14); border: 1px solid rgba(255, 159, 10, 0.45); border-radius: 6px;"
            )
        else:
            self.lbl_adsb_summary.setText(
                f"在线 {act_n} · 定位 {pos_n} · 累计 {tot_n}  |  {snap['total_frames']} 帧 ({snap['frames_per_sec']:.1f} /s)"
            )
            self.lbl_adsb_summary.setStyleSheet(f"{self._mono_css} color: #D1D1D6; font-size: 11px;")
            self.lbl_adsb_status_badge.setText("运行中")
            self.lbl_adsb_status_badge.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #30D158; "
                "padding: 4px 10px; background: rgba(48, 209, 88, 0.14); border: 1px solid rgba(48, 209, 88, 0.45); border-radius: 6px;"
            )

        rng_txt = f"{max_rng:.1f} km" if max_rng > 0.0 else "-- km"
        self.lbl_adsb_range_badge.setText(f"MAX {rng_txt}")
        self.lbl_adsb_stats_card.setText(
            f"<div style='line-height:155%; color:#8E8E93; {self._mono_css} font-size:11px;'>"
            f"在线目标 <b style='color:#5AC8FA;'>{act_n}</b> · 定位 {pos_n} · 累计 {tot_n}<br>"
            f"有效报文 <b style='color:#F2F2F7;'>{snap['total_frames']}</b> · {snap['frames_per_sec']:.1f} /s · 纠错 {snap['fixed_1bit']}<br>"
            f"最远距离 <b style='color:#BF9EFF;'>{rng_txt}</b>"
            f"</div>"
        )

        # Apply search & positioned-only filters
        kw = self.adsb_search_edit.text().strip().lower()
        pos_only = self.chk_adsb_pos_only.isChecked()
        rows = []
        for r in snap["aircraft"]:
            if pos_only and (r["lat"] is None or r["lon"] is None):
                continue
            if kw:
                hay = f"{r['icao']} {r['callsign']} {r['airline']} {r['country']} {r['category']} {r['squawk']}".lower()
                if kw not in hay:
                    continue
            rows.append(r)

        self._adsb_last_rows = {r["icao"]: r for r in rows}
        self.adsb_map.set_aircraft(rows, self._adsb_selected_icao)

        self.adsb_table.setRowCount(len(rows))
        sel_row = -1
        for i, r in enumerate(rows):
            stale = r["age_s"] > 60.0
            dim = QtGui.QBrush(QtGui.QColor("#6e7681"))

            it_icao = QtWidgets.QTableWidgetItem(r["icao"])
            it_icao.setForeground(dim if stale else QtGui.QBrush(QtGui.QColor("#66e5ff")))

            cs_txt = r["callsign"] or "-"
            if r["airline"]:
                cs_txt = f"{cs_txt} ({r['airline']})"
            it_cs = QtWidgets.QTableWidgetItem(cs_txt)
            it_cs.setForeground(dim if stale else QtGui.QBrush(QtGui.QColor("#fff8a4")))

            cat_txt = f"{r['country']} · {r['category']}" if r["category"] else r["country"]
            it_cat = QtWidgets.QTableWidgetItem(cat_txt)

            alt_txt = f"{r['alt_m']:,}m ({r['alt_ft']:,}ft)" if r["alt_ft"] is not None else "-"
            it_alt = QtWidgets.QTableWidgetItem(alt_txt)

            spd_txt = f"{r['speed_kmh']}km/h ({r['speed_kt']:.0f}kt)" if r["speed_kt"] is not None else "-"
            it_spd = QtWidgets.QTableWidgetItem(spd_txt)

            hdg_txt = f"{r['heading_deg']:.0f}° {r['heading_cn']}" if r["heading_deg"] is not None else "-"
            it_hdg = QtWidgets.QTableWidgetItem(hdg_txt)

            vr = r["vrate_fpm"]
            if vr is None:
                vr_txt, vr_col = "-", "#8E8E93"
            elif vr > 100:
                vr_txt, vr_col = f"+{vr}", "#30D158"
            elif vr < -100:
                vr_txt, vr_col = f"{vr}", "#FF9F0A"
            else:
                vr_txt, vr_col = "0", "#8E8E93"
            it_vr = QtWidgets.QTableWidgetItem(vr_txt)
            it_vr.setForeground(dim if stale else QtGui.QBrush(QtGui.QColor(vr_col)))

            dist_txt = f"{r['dist_km']:.1f}km" if r.get("dist_km") is not None else "-"
            it_dist = QtWidgets.QTableWidgetItem(dist_txt)
            if not stale and r.get("dist_km") is not None:
                it_dist.setForeground(QtGui.QBrush(QtGui.QColor("#d2a8ff")))

            if r["lat"] is not None and r["lon"] is not None:
                pos_txt = f"{abs(r['lat']):.4f}°{'N' if r['lat'] >= 0 else 'S'}, {abs(r['lon']):.4f}°{'E' if r['lon'] >= 0 else 'W'}"
            else:
                pos_txt = "等待位置帧"
            it_pos = QtWidgets.QTableWidgetItem(pos_txt)

            if r["on_ground"]:
                st_txt, st_col = (f"{r['squawk']} 地面" if r["squawk"] else "地面滑行"), "#79c0ff"
            elif r["emergency"] != "正常":
                st_txt, st_col = (f"{r['squawk']} {r['emergency']}" if r["squawk"] else r["emergency"]), "#ff7b72"
            else:
                st_txt, st_col = (r["squawk"] if r["squawk"] else "正常"), "#b0bac6"
            it_st = QtWidgets.QTableWidgetItem(st_txt)
            it_st.setForeground(dim if stale else QtGui.QBrush(QtGui.QColor(st_col)))

            age_s = int(r["age_s"])
            it_cnt = QtWidgets.QTableWidgetItem(f"{r['msgs']} / {age_s}s")

            items = [it_icao, it_cs, it_cat, it_alt, it_spd, it_hdg, it_vr, it_dist, it_pos, it_st, it_cnt]
            for ci, it in enumerate(items):
                if stale and ci not in (0, 1, 6, 9):
                    it.setForeground(dim)
                self.adsb_table.setItem(i, ci, it)

            if r["icao"] == self._adsb_selected_icao:
                sel_row = i

        if sel_row >= 0:
            self.adsb_table.selectRow(sel_row)
            self._update_adsb_detail_card()
        elif rows and not self._adsb_selected_icao:
            self._adsb_selected_icao = rows[0]["icao"]
            self.adsb_table.selectRow(0)
            self.adsb_map.set_aircraft(rows, self._adsb_selected_icao)
            self._update_adsb_detail_card()

    def _tune_from_heatmap(self, target_f: float, source_label: str):
        self.engine.tune_vfo(target_f, recenter_if_outside=True)
        self._updating_ui = True
        self.freq_widget.set_frequency_hz(int(round(target_f * 1e6)), emit_signal=False)
        self.vfo_line.setPos(target_f)
        self.wf_vfo_line.setPos(target_f)
        self.hm_vfo_line1.setPos(target_f)
        self.hm_vfo_line2.setPos(target_f)
        self._updating_ui = False
        self.lbl_band_usage.setText(f"波段: {describe_freq_band(target_f)}")
        self._sync_top_fav_btn()
        if not self.engine.is_running:
            sr = self._current_sample_rate()
            half = (sr * 0.5) / 1e6
            self.spec_plot.setXRange(target_f - half, target_f + half, padding=0.0)
        self._refresh_overlays()
        self._schedule_save_settings()
        self.status_lbl.setText(f"已从{source_label}切频至 {target_f:.4f} MHz")

    def _on_hm_rank_clicked(self, row: int, _col: int):
        it = self.hm_rank_table.item(row, 0)
        if it:
            try:
                self._tune_from_heatmap(float(it.text()), "热力排行")
            except ValueError:
                pass

    def _on_hm_freq_clicked(self, f: float):
        if not (24.0 <= f <= 1764.0):
            return
        target_f = float(f)
        # Smart snap to nearest discovered active peak within 2.5% of visible span
        if len(self._hm_last_freqs) > 0:
            span = max(0.2, self._hm_last_span[1] - self._hm_last_span[0])
            snap_tol = max(0.015, span * 0.025)
            idx = int(np.argmin(np.abs(self._hm_last_freqs - target_f)))
            if abs(float(self._hm_last_freqs[idx]) - target_f) <= snap_tol:
                target_f = float(self._hm_last_freqs[idx])
        self._tune_from_heatmap(target_f, "热力图")

    def _on_hm_clear(self):
        self.engine.heatmap.reset()
        self._refresh_hm_rank_table()
        self._refresh_heatmap_views(force=True)
        self.status_lbl.setText("已清空活跃频点热力图统计")

    def _on_hm_export_csv(self):
        d = self.engine.recorder.session_dir
        d.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = d / f"active_freq_heatmap_{ts}.csv"
        metric = self.hm_metric_combo.currentData() or "duty"
        n = self.engine.heatmap.export_csv(out_p, sort_by=metric)
        self.status_lbl.setText(f"已导出 {n} 个活跃频点至 {out_p.name}")
        QtWidgets.QMessageBox.information(self, "导出成功", f"已导出 {n} 个活跃频点统计到：\n{out_p}")

    def _on_hm_export_png(self):
        d = self.engine.recorder.session_dir
        d.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_p = d / f"active_freq_heatmap_{ts}.png"
        self._refresh_heatmap_views(force=True)
        pix = self.hm_vsplit.grab()
        pix.save(str(out_p))
        self.status_lbl.setText(f"已保存热力图截图: {out_p.name}")
        QtWidgets.QMessageBox.information(self, "导出成功", f"活跃频点热力图已保存至：\n{out_p}")

    def _refresh_hm_rank_table(self):
        metric = self.hm_metric_combo.currentData() if hasattr(self, "hm_metric_combo") else "duty"
        rows = self.engine.heatmap.get_top_channels(limit=35, sort_by=metric or "duty")
        self.scan_tabs.setTabText(1, f"排行 ({len(rows)})" if rows else "排行")
        if self.scan_tabs.currentIndex() != 1:
            return
        self.hm_rank_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            norm = min(1.0, max(0.0, r["heat_score"] / 100.0))
            col = _heat_qcolor(max(0.28, norm))
            it_f = QtWidgets.QTableWidgetItem(f"{r['freq_mhz']:.4f}")
            it_f.setForeground(QtGui.QBrush(col))
            it_f.setToolTip(f"{r['band_name']} | 制式: {r['mode_hint']} | 命中 {r['hits']} 次 | 最近: {r['last_seen_str']}")
            it_d = QtWidgets.QTableWidgetItem(f"{r['duty_pct']:.0f}%")
            it_d.setForeground(QtGui.QBrush(col))
            it_s = QtWidgets.QTableWidgetItem(f"+{r['max_snr_db']:.1f}")
            it_t = QtWidgets.QTableWidgetItem(f"{r['active_sec']:.0f}s")
            self.hm_rank_table.setItem(i, 0, it_f)
            self.hm_rank_table.setItem(i, 1, it_d)
            self.hm_rank_table.setItem(i, 2, it_s)
            self.hm_rank_table.setItem(i, 3, it_t)

    def _refresh_heatmap_views(self, force: bool = False):
        if not force and self.right_tabs.currentIndex() != 1:
            return
        scope = self.hm_scope_combo.currentData() or "AUTO"
        metric = self.hm_metric_combo.currentData() or "duty"
        scan_lo = self.scan_lo.value() if self.engine.scanner.mode == "RANGE" else None
        scan_hi = self.scan_hi.value() if self.engine.scanner.mode == "RANGE" else None
        ref_c = self.engine.center_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)

        data = self.engine.heatmap.get_heatmap_payload(
            scope=scope,
            metric=metric,
            ref_center_mhz=ref_c,
            scan_lo=scan_lo,
            scan_hi=scan_hi,
        )
        f_lo, f_hi = data["f_lo_mhz"], data["f_hi_mhz"]
        span = max(f_hi - f_lo, 0.2)
        self._hm_last_span = (f_lo, f_hi)
        self._hm_last_freqs = data["ch_freqs"]

        # Summary header
        m_sec = int(data["monitored_sec"])
        mm, ss = divmod(m_sec, 60)
        hh, mm = divmod(mm, 60)
        t_str = f"{hh:02d}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"
        self.lbl_hm_summary.setText(
            f"{data['total_channels']} 频点 (视野 {data['in_span_count']}) · "
            f"监测 {t_str} · {f_lo:.3f}–{f_hi:.3f} MHz"
        )

        # 1. Upper 1D Thermal Frequency Bar Chart
        xs = data["ch_freqs"]
        ys = data["ch_vals"]
        lbl_style = {"color": "#7C7F89", "font-size": "10px"}
        if metric == "snr":
            self.hm_bar_plot.setLabel("left", "峰值 SNR", units="dB", **lbl_style)
            y_max = max(38.0, float(np.max(ys)) * 1.32) if len(ys) > 0 else 38.0
            norm_den = max(y_max * 0.78, 25.0)
        elif metric == "airtime":
            self.hm_bar_plot.setLabel("left", "累计活跃", units="s", **lbl_style)
            y_max = max(12.0, float(np.max(ys)) * 1.35) if len(ys) > 0 else 12.0
            norm_den = max(y_max * 0.78, 5.0)
        else:
            self.hm_bar_plot.setLabel("left", "活跃占比", units="%", **lbl_style)
            y_max = 128.0
            norm_den = 100.0

        bar_w = max(0.010, min(span / 85.0, 0.25))
        if len(xs) > 0:
            brushes = [pg.mkBrush(_heat_qcolor(0.22 + 0.78 * min(1.0, float(v) / norm_den))) for v in ys]
            self.hm_bar_item.setOpts(x=xs, height=ys, width=bar_w, brushes=brushes, pen=pg.mkPen(None))
        else:
            self.hm_bar_item.setOpts(x=[], height=[], width=bar_w)

        self.hm_bar_plot.setXRange(f_lo, f_hi, padding=0.0)
        self.hm_bar_plot.setYRange(0.0, y_max, padding=0.0)

        # Clear & redraw top-6 hotspot labels without overlapping
        for it in self._hm_label_items:
            self.hm_bar_plot.removeItem(it)
        self._hm_label_items.clear()

        if len(xs) > 0:
            order = np.argsort(ys)[::-1]
            placed_x: list[float] = []
            min_sep = span * 0.085
            for idx in order:
                if len(placed_x) >= 6:
                    break
                fx = float(xs[idx])
                vy = float(ys[idx])
                if any(abs(fx - px) < min_sep for px in placed_x):
                    continue
                placed_x.append(fx)
                if metric == "snr":
                    v_txt = f"+{vy:.1f}dB"
                elif metric == "airtime":
                    v_txt = f"{vy:.0f}s"
                else:
                    v_txt = f"{vy:.0f}%"
                lbl = pg.TextItem(
                    text=f"{fx:.4f}\n{v_txt}",
                    color="#F5E6A3",
                    anchor=(0.5, 1.0),
                    fill=pg.mkBrush(20, 22, 28, 220),
                    border=pg.mkPen(248, 134, 30, 140, width=0.8),
                )
                lbl.setFont(make_mono_font(8, bold=False))
                lbl.setPos(fx, min(vy + y_max * 0.025, y_max * 0.96))
                lbl.setZValue(25)
                self.hm_bar_plot.addItem(lbl)
                self._hm_label_items.append(lbl)

        # 2. Lower 2D Time x Frequency Thermal Image
        img = data["img_2d"]  # (n_t, n_fb), row 0 = newest
        n_t = max(1, int(data["n_time_rows"]))
        self.hm_2d_item.setImage(img.T, autoLevels=False, levels=(0.0, 32.0))
        self.hm_2d_item.setRect(QtCore.QRectF(f_lo, 0.0, span, float(n_t)))
        self.hm_2d_plot.setYRange(0.0, float(max(n_t, 10)), padding=0.0)

        vfo = self.engine.vfo_mhz if self.engine.is_running else (self.freq_widget.frequency_hz / 1e6)
        self.hm_vfo_line1.setPos(vfo)
        self.hm_vfo_line2.setPos(vfo)

    def _add_rec_table_row(self, rec: dict, checked: bool = False):
        """Insert a recorded/imported/merged clip at row 0 with selection checkbox."""
        self._updating_rec_checks = True
        try:
            r = 0
            self.rec_table.insertRow(r)
            wav_p = rec.get("wav", "")
            iq_p = rec.get("iq_file", "")
            file_tip = wav_p or iq_p
            tip = f"{rec.get('tag', '')}\n{file_tip}".strip()

            it_chk = QtWidgets.QTableWidgetItem("")
            it_chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            it_chk.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
            it_chk.setData(QtCore.Qt.UserRole, wav_p)
            it_chk.setData(QtCore.Qt.UserRole + 1, iq_p)
            it_chk.setData(QtCore.Qt.UserRole + 2, float(rec.get("freq_mhz", 0.0)))
            it_chk.setData(QtCore.Qt.UserRole + 3, rec.get("mode", ""))
            it_chk.setToolTip(tip)

            it_time = QtWidgets.QTableWidgetItem(rec.get("time", "-"))
            freq_v = float(rec.get("freq_mhz", 0.0))
            it_freq = QtWidgets.QTableWidgetItem(f"{freq_v:.4f}" if freq_v > 0 else "-")
            it_mode = QtWidgets.QTableWidgetItem(rec.get("mode", "-"))
            dur_v = float(rec.get("dur_s", 0.0))
            it_dur = QtWidgets.QTableWidgetItem(f"{dur_v:.1f}s" if dur_v > 0 else "-")

            is_merged = rec.get("source") == "MERGE"
            for it in (it_time, it_freq, it_mode, it_dur):
                it.setToolTip(tip)
                if is_merged:
                    it.setForeground(QtGui.QBrush(QtGui.QColor("#3fb950")))

            self.rec_table.setItem(r, 0, it_chk)
            self.rec_table.setItem(r, 1, it_time)
            self.rec_table.setItem(r, 2, it_freq)
            self.rec_table.setItem(r, 3, it_mode)
            self.rec_table.setItem(r, 4, it_dur)
        finally:
            self._updating_rec_checks = False
        self._update_rec_selection_summary()

    def _update_rec_selection_summary(self):
        total = self.rec_table.rowCount()
        checked = 0
        for r in range(total):
            it = self.rec_table.item(r, 0)
            if it is not None and it.checkState() == QtCore.Qt.Checked:
                checked += 1

        self.lbl_rec_sel_count.setText(f"{checked}/{total}")
        self.lbl_rec_sel_count.setStyleSheet(
            f"{self._mono_css} color: #5AC8FA; font-weight: 600; font-size: 11px;"
            if checked > 0 else f"{self._mono_css} color: #8E8E93; font-size: 11px;"
        )
        self.btn_merge_selected.setText(f"合并 ({checked})" if checked > 0 else "合并")

        self.rec_select_all_chk.blockSignals(True)
        self.rec_select_all_chk.setChecked(total > 0 and checked == total)
        self.rec_select_all_chk.blockSignals(False)

    def _on_rec_select_all_clicked(self, checked: bool):
        total = self.rec_table.rowCount()
        if total == 0:
            self.rec_select_all_chk.blockSignals(True)
            self.rec_select_all_chk.setChecked(False)
            self.rec_select_all_chk.blockSignals(False)
            return
        state = QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked
        self._updating_rec_checks = True
        try:
            for r in range(total):
                it = self.rec_table.item(r, 0)
                if it is not None:
                    it.setCheckState(state)
        finally:
            self._updating_rec_checks = False
        self._update_rec_selection_summary()

    def _on_rec_item_changed(self, item: QtWidgets.QTableWidgetItem):
        if self._updating_rec_checks or item.column() != 0:
            return
        self._update_rec_selection_summary()

    def _on_import_rec_files(self):
        import json as _json
        import wave as _wave
        from core.recorder import RECORD_BASE

        start_dir = str(self.engine.recorder.session_dir if self.engine.recorder.session_dir.exists() else RECORD_BASE)
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "导入录制文件",
            start_dir,
            "录制文件 (*.wav *.cf32 *.cu8);;WAV 音频 (*.wav);;IQ 源数据 (*.cf32 *.cu8)",
        )
        if not paths:
            return

        # Deduplicate files already present in table
        existing = set()
        for r in range(self.rec_table.rowCount()):
            it = self.rec_table.item(r, 0)
            if it is not None:
                p_cur = it.data(QtCore.Qt.UserRole) or it.data(QtCore.Qt.UserRole + 1)
                if p_cur:
                    existing.add(str(Path(p_cur).resolve()))

        # Sort chronologically (oldest first -> inserted at row 0 so newest stays on top)
        file_objs = []
        for s in paths:
            p = Path(s)
            if p.exists() and str(p.resolve()) not in existing:
                file_objs.append(p)
        file_objs.sort(key=lambda p: (p.stat().st_mtime, p.name))

        added = 0
        for p in file_objs:
            ext = p.suffix.lower()
            mtime_str = datetime.fromtimestamp(p.stat().st_mtime).strftime("%H:%M:%S")
            freq_mhz = 0.0
            dur_s = 0.0
            mode_lbl = "WAV" if ext == ".wav" else ("IQ·cf32" if ext == ".cf32" else "IQ·cu8")
            if ext == ".wav":
                try:
                    with _wave.open(str(p), "rb") as w:
                        sr = max(1, w.getframerate())
                        dur_s = round(w.getnframes() / float(sr), 2)
                except Exception:
                    pass
                rec = {
                    "time": mtime_str, "freq_mhz": freq_mhz, "mode": mode_lbl,
                    "dur_s": dur_s, "tag": f"导入: {p.name}", "source": "IMPORT",
                    "wav": str(p), "iq_file": "",
                }
            else:
                jp = p.with_suffix(".json")
                if jp.exists():
                    try:
                        m = _json.loads(jp.read_text(encoding="utf-8"))
                        freq_mhz = float(m.get("freq_mhz", 0.0))
                        dur_s = float(m.get("dur_s", 0.0))
                        if m.get("mode"):
                            mode_lbl = str(m["mode"])
                    except Exception:
                        pass
                rec = {
                    "time": mtime_str, "freq_mhz": freq_mhz, "mode": mode_lbl,
                    "dur_s": dur_s, "tag": f"导入: {p.name}", "source": "IMPORT",
                    "wav": "", "iq_file": str(p),
                }
            self._add_rec_table_row(rec, checked=True)
            added += 1

        if added > 0:
            self.status_lbl.setText(f"已导入并勾选 {added} 个录制文件")

    def _on_rec_double_clicked(self, row: int, col: int):
        if col == 0:
            return
        it = self.rec_table.item(row, 0)
        if not it:
            return
        wav_p = it.data(QtCore.Qt.UserRole)
        iq_p = it.data(QtCore.Qt.UserRole + 1)
        if wav_p and Path(wav_p).exists():
            play_wav_file_async(Path(wav_p))
            self.status_lbl.setText(f"正在播放: {Path(wav_p).name}")
        elif iq_p and Path(iq_p).exists():
            try:
                subprocess.Popen(["explorer", "/select,", str(Path(iq_p))])
            except Exception:
                os.startfile(str(Path(iq_p).parent))
            self.status_lbl.setText(f"已定位源数据文件: {Path(iq_p).name}")

    def _on_open_rec_dir(self):
        d = self.engine.recorder.session_dir
        d.mkdir(parents=True, exist_ok=True)
        os.startfile(str(d))

    def _on_merge_selected(self):
        # Collect checked rows in chronological order (bottom = oldest -> top = newest)
        selected_entries: list[dict] = []
        for r in range(self.rec_table.rowCount() - 1, -1, -1):
            it = self.rec_table.item(r, 0)
            if it is None or it.checkState() != QtCore.Qt.Checked:
                continue
            wav_p = it.data(QtCore.Qt.UserRole) or ""
            iq_p = it.data(QtCore.Qt.UserRole + 1) or ""
            p = wav_p or iq_p
            if p:
                selected_entries.append({
                    "path": p,
                    "freq_mhz": float(it.data(QtCore.Qt.UserRole + 2) or 0.0),
                    "mode": str(it.data(QtCore.Qt.UserRole + 3) or ""),
                })

        if len(selected_entries) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "提示",
                "请先在录制列表中勾选至少 2 个文件后再合并。\n（可点击列表左上角「全选」快速选中全部文件）",
            )
            return

        res = self.engine.recorder.merge_selected_files(selected_entries)
        outs = res.get("outputs") or []
        skipped = res.get("skipped") or []
        if outs:
            for out in outs:
                self._add_rec_table_row(out["rec"], checked=False)
            lines = [
                f"• {o['path'].parent.name}/{o['path'].name}  （{o['count']} 段 · {o['dur_s']:.1f}s）"
                for o in outs
            ]
            msg = f"已将选中文件按时间顺序合并完成（已添加到列表顶部，双击可试听）：\n\n" + "\n".join(lines)
            if skipped:
                msg += "\n\n已跳过：\n" + "\n".join(f"• {s}" for s in skipped)
            self.status_lbl.setText(f"合并完成: {outs[0]['path'].name}")
            QtWidgets.QMessageBox.information(self, "选中文件合并完成", msg)
        else:
            QtWidgets.QMessageBox.warning(self, "无法合并", res.get("error") or "选中文件无法合并。")

    # =========================================================================
    # 30 FPS UI Refresh Loop
    # =========================================================================

    def _on_tick(self):
        snap = self.engine.get_ui_snapshot()

        for rec in self.engine.pop_new_clips():
            self._add_rec_table_row(rec, checked=False)

        if not snap["running"]:
            return

        now_ui = time.monotonic()

        # In ADS-B mode: skip heavy Radio spectrum/waterfall/heatmap redraws and refresh Radar Map + Table at 2 Hz
        if self._app_mode == "ADSB":
            if (now_ui - self._last_adsb_ui_t) >= 0.45:
                self._last_adsb_ui_t = now_ui
                self._refresh_adsb_table()
                asnap = self.engine.adsb.get_snapshot(max_age_sec=300.0)
                self.status_lbl.setText(
                    f"ADS-B  |  1090.000 MHz · {self.engine.sample_rate / 1e6:.3f} MS/s  ·  "
                    f"在线 {asnap['active_count']} (定位 {asnap['positioned_count']})  ·  "
                    f"{asnap['frames_per_sec']:.1f} /s  ·  丢包 {snap['q_drop']}  ·  削波 {snap['clip_pct']:.3f}%"
                )
            return

        freqs = snap["freqs_mhz"]
        psd = snap["psd_db"]
        floor_db = snap["floor_db"]
        vfo = snap["vfo_mhz"]
        act_mode = snap["active_mode"]

        wf_changed = (snap["wf_seq"] != self._last_wf_seq and len(freqs) == len(psd) and len(freqs) > 16)
        if wf_changed:
            self._last_wf_seq = snap["wf_seq"]
            f_disp, p_disp = self._downsample_psd_peak(freqs, psd, self._wf_max_cols)
            f0, f1 = float(f_disp[0]), float(f_disp[-1])
            span_key = (len(p_disp), round(f0, 3), round(f1, 3))
            if span_key != self._last_spec_span_key:
                self._last_spec_span_key = span_key
                self._psd_smooth = None
                self._psd_max_hold = None

            if self._wf_img.shape[1] != len(p_disp):
                self._wf_cols = len(p_disp)
                self._wf_img = np.full((self._wf_rows, self._wf_cols), floor_db, dtype=np.float32)
                self._wf_u8 = np.zeros((self._wf_rows, self._wf_cols), dtype=np.uint8)

            lo = floor_db + self._wf_offset_db
            hi = lo + max(1.0, self._wf_range_db)
            row_u8 = np.clip((p_disp - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
            # In-place row shift on compact 220x1024 uint8 buffer (~225 KB vs 4.26 MB float32!)
            self._wf_img[1:] = self._wf_img[:-1]
            self._wf_img[0] = p_disp
            self._wf_u8[1:] = self._wf_u8[:-1]
            self._wf_u8[0] = row_u8

            # Exponential FFT smoothing for clean spectrum trace
            if self._fft_smooth_alpha > 0.01 and self._psd_smooth is not None and len(self._psd_smooth) == len(p_disp):
                a = self._fft_smooth_alpha
                self._psd_smooth = (a * self._psd_smooth + (1.0 - a) * p_disp).astype(np.float32)
            else:
                self._psd_smooth = p_disp.astype(np.float32, copy=True)

            # Peak Hold (Max Hold) envelope tracking
            if self._max_hold_enabled:
                if self._psd_max_hold is None or len(self._psd_max_hold) != len(p_disp):
                    self._psd_max_hold = p_disp.astype(np.float32, copy=True)
                else:
                    self._psd_max_hold = np.maximum(self._psd_max_hold - 0.03, p_disp)

            if self.right_tabs.currentIndex() == 0:
                self._last_floor_db = float(floor_db)
                self.spec_curve.setData(f_disp, self._psd_smooth)
                if self._max_hold_enabled and self._psd_max_hold is not None:
                    self.max_hold_curve.setData(f_disp, self._psd_max_hold)
                self.floor_line.setPos(floor_db)
                self.sq_line.setPos(floor_db + self.engine.squelch_snr_db)
                self.wf_scale.set_levels(lo, hi)
                # Throttle waterfall QImage upload to ~16 FPS (prevents GUI GIL starvation at 2.4 MS/s!)
                if (now_ui - self._last_wf_draw_t) >= 0.060:
                    self._last_wf_draw_t = now_ui
                    self.wf_item.setImage(self._wf_u8.T, autoLevels=False, levels=(0, 255))
                    self.wf_item.setRect(QtCore.QRectF(f0, 0, f1 - f0, self._wf_rows))
                self.spec_plot.setXRange(f0, f1, padding=0.0)

        # Update offline IQ file seek bar & elapsed/total time
        if snap.get("source_type") == "FILE":
            cur_s, tot_s, ratio = snap.get("file_progress", (0.0, 0.0, 0.0))
            cm, cs = divmod(int(cur_s), 60)
            tm, ts = divmod(int(tot_s), 60)
            self.lbl_iq_time.setText(f"{cm:02d}:{cs:02d} / {tm:02d}:{ts:02d}")
            if not self._iq_seeking:
                self.iq_seek_slider.blockSignals(True)
                self.iq_seek_slider.setValue(int(round(ratio * 1000.0)))
                self.iq_seek_slider.blockSignals(False)

        self._updating_ui = True
        self.freq_widget.set_frequency_hz(int(round(vfo * 1e6)), emit_signal=False)
        self.vfo_line.setPos(vfo)
        self.wf_vfo_line.setPos(vfo)
        self.hm_vfo_line1.setPos(vfo)
        self.hm_vfo_line2.setPos(vfo)
        bw_hz = float(snap.get("vfo_bw_hz", self.engine.get_current_bandwidth_hz(act_mode)))
        half_bw_mhz = (bw_hz * 0.5) / 1e6
        self.vfo_region.setRegion((vfo - half_bw_mhz, vfo + half_bw_mhz))
        # Sync bandwidth slider when mode changes
        if act_mode != self._last_mode_for_bw:
            self._sync_bw_controls(act_mode, bw_hz)
        self._updating_ui = False
        self._sync_top_fav_btn()

        # Refresh Band Plan ribbon & floating bandwidth badge only when spectrum updates
        if wf_changed and self.right_tabs.currentIndex() == 0:
            self._refresh_overlays()

        # Top bar badges
        m_txt = f"{act_mode} · AUTO" if self.engine.mode_req == "AUTO" else f"{act_mode} · LOCK"
        self.lbl_mode_badge.setText(m_txt)
        self.lbl_band_usage.setText(f"波段: {snap.get('band_name', describe_freq_band(vfo))}")
        snr_v = max(0, min(35, int(round(snap["vfo_snr_db"]))))
        self.snr_bar.setValue(snr_v)
        sq_txt = "开" if snap["squelch_open"] else "关"
        self.snr_bar.setFormat(f"SNR +{snap['vfo_snr_db']:.1f} dB · 静噪{sq_txt}")

        is_rec_now = bool(snap["vfo_recording"])
        if is_rec_now != self._last_rec_badge:
            self._last_rec_badge = is_rec_now
            if is_rec_now:
                self.lbl_rec_badge.setStyleSheet(
                    f"{self._mono_css} font-size: 11px; font-weight: 600; color: #FFFFFF; "
                    "padding: 4px 9px; background: #D93830; border: 1px solid #FF453A; border-radius: 6px;"
                )
            else:
                self.lbl_rec_badge.setStyleSheet(
                    f"{self._mono_css} font-size: 11px; font-weight: 600; color: #5C5E66; "
                    "padding: 4px 9px; background: #141519; border: 1px solid #2A2C34; border-radius: 6px;"
                )

        # Left telemetry card
        amr = snap["amr_info"]
        self.lbl_amr_reason.setText(f"识别: {amr.get('reason', '-')} ({amr.get('bw_khz', 0)} kHz)")

        if act_mode == "DMR":
            dt = snap["dmr_telem"]
            cc_str = str(dt["cc"]) if dt["cc"] >= 0 else "-"
            if dt["enc_status"] == "encrypted":
                alg_s = f" · {dt['alg_info']}" if dt.get("alg_info") else ""
                enc_html = f"<span style='color:#FF6961; font-weight:600;'>已加密{alg_s} (静音)</span>"
            elif dt["enc_status"] == "clear":
                enc_html = "<span style='color:#30D158; font-weight:600;'>明文</span>"
            elif dt["enc_status"] == "detecting":
                enc_html = "<span style='color:#FF9F0A;'>检测信令中</span>"
            elif dt["enc_status"] == "idle":
                enc_html = "<span style='color:#7CC4FA;'>IDLE</span>"
            else:
                enc_html = "<span style='color:#8E8E93;'>等待同步</span>"

            sync_txt = "锁定" if dt["sync"] else "守听"
            sync_col = "#30D158" if dt["sync"] else "#8E8E93"
            clk_ppm = float(dt.get("clock_ppm", 0.0))
            clk_s = f" · {clk_ppm:+.0f} ppm" if abs(clk_ppm) >= 2.0 else ""
            new_html = (
                f"<div style='line-height:145%; {self._mono_css} font-size:11px;'>"
                f"<span style='color:#5AC8FA; font-weight:600;'>DMR</span> "
                f"<span style='color:{sync_col};'>[{sync_txt}]</span>"
                f"<span style='color:#98989F;'> · {dt['frame_type']}{clk_s}</span><br>"
                f"<span style='color:#E5E5EA;'>CC {cc_str} · {dt['slot']} · {dt['call_type']}</span><br>"
                f"<span style='color:#E5E5EA;'>SRC {dt['src']} → TGT {dt['tgt']}</span><br>"
                f"<span style='color:#8E8E93;'>加密 </span>{enc_html}"
                f"</div>"
            )
            if self.lbl_proto_detail.text() != new_html:
                self.lbl_proto_detail.setText(new_html)
                self.lbl_proto_detail.updateGeometry()
        elif act_mode == "NFM":
            ct = snap["ctcss_hz"]
            self.lbl_proto_detail.setText(
                f"<span style='color:#5AC8FA; {self._mono_css}'>NFM · CTCSS {ct:.1f} Hz</span>"
                if ct > 0 else f"<span style='color:#5AC8FA; {self._mono_css}'>NFM · 无亚音</span>"
            )
        elif act_mode == "WFM":
            pil = "立体声" if snap["wfm_pilot"] else "单声道"
            ri = snap.get("rds_info") or self.engine.wfm.rds.get_info()
            if ri["synced"]:
                rds_st = f"<span style='color:#30D158;'>[RDS {ri['groups_ok']}]</span>"
            elif ri["carrier_detected"]:
                rds_st = f"<span style='color:#FF9F0A;'>[57kHz +{ri['carrier_snr_db']:.0f}dB]</span>"
            else:
                rds_st = "<span style='color:#8E8E93;'>[无 RDS]</span>"

            lines = [
                f"<span style='color:#5AC8FA; font-weight:600;'>WFM ({pil})</span> {rds_st}"
            ]
            if ri["synced"] or ri["pi"] or ri["ps"] or ri["rt"]:
                ps_s = html.escape(ri["ps"]) if ri["ps"] else "-"
                pi_s = ri["pi"] or "-"
                pty_s = html.escape(ri["pty_name"])
                lines.append(
                    f"<span style='color:#F5E6A3;'>PS {ps_s}</span>"
                    f"<span style='color:#E5E5EA;'> · PI {pi_s} · {pty_s}</span>"
                )
                flags = ["音乐" if ri["music"] else "语音"]
                if ri["ta"]:
                    flags.append("<span style='color:#FF6961;'>TA</span>")
                elif ri["tp"]:
                    flags.append("TP")
                meta_parts = [" · ".join(flags)]
                if ri["ct"]:
                    meta_parts.append(html.escape(ri["ct"]))
                if ri["af"]:
                    af_str = "/".join(f"{f:.1f}" for f in ri["af"][:4])
                    meta_parts.append(f"AF {af_str}")
                lines.append(f"<span style='color:#98989F;'>{' · '.join(meta_parts)}</span>")
                if ri["rt"]:
                    rt_esc = html.escape(ri["rt"][:64])
                    lines.append(f"<span style='color:#8E8E93;'>RT </span><span style='color:#E5E5EA;'>{rt_esc}</span>")

            new_html = f"<div style='line-height:145%; {self._mono_css} font-size:11px;'>{'<br>'.join(lines)}</div>"
            if self.lbl_proto_detail.text() != new_html:
                self.lbl_proto_detail.setText(new_html)
                self.lbl_proto_detail.updateGeometry()
        elif act_mode == "AM":
            self.lbl_proto_detail.setText(f"<span style='color:#5AC8FA; {self._mono_css}'>AM · AGC</span>")
        elif act_mode in ("USB", "LSB"):
            bw_k = self.engine.get_current_bandwidth_hz(act_mode) / 1000.0
            self.lbl_proto_detail.setText(
                f"<span style='color:#5AC8FA; {self._mono_css}'>{act_mode} · BW {bw_k:.1f} kHz</span>"
            )
        elif act_mode == "CW":
            self.lbl_proto_detail.setText(
                f"<span style='color:#5AC8FA; {self._mono_css}'>CW · BFO {self.bfo_slider.value()} Hz</span>"
            )

        # Scanner & peaks table (throttled to ~5 Hz -> avoids reallocating 48 QTableWidgetItems 30x/sec!)
        self.lbl_scan_status.setText(snap["scanner_status"])
        if (now_ui - self._last_peaks_ui_t) >= 0.20 and self.scan_tabs.currentIndex() == 0:
            self._last_peaks_ui_t = now_ui
            peaks = snap["peaks"]
            self.peaks_table.setRowCount(len(peaks))
            for i, pk in enumerate(peaks):
                self.peaks_table.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{pk['freq_mhz']:.4f}"))
                self.peaks_table.setItem(i, 1, QtWidgets.QTableWidgetItem(f"+{pk['snr_db']:.1f}"))
                self.peaks_table.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{pk['bw_khz']:.1f}k"))

        # Throttled (~2 Hz) refresh for active-frequency heatmap ranking & 2D heatmap
        if (now_ui - self._last_hm_ui_t) >= 0.45:
            self._last_hm_ui_t = now_ui
            self._refresh_hm_rank_table()
            if self.right_tabs.currentIndex() == 1:
                self._refresh_heatmap_views()

        rec_s = "REC" if snap["vfo_recording"] else "待机"
        self.status_lbl.setText(
            f"运行中  |  中心 {snap['center_mhz']:.3f} MHz  ·  {snap['sample_rate']/1e6:.3f} MS/s  ·  "
            f"底噪 {floor_db:.1f} dBFS  ·  丢包 {snap['q_drop']}  ·  削波 {snap['clip_pct']:.3f}%  ·  {rec_s}"
        )

    def closeEvent(self, event: QtGui.QCloseEvent):
        self._save_settings_timer.stop()
        self._save_settings_now()
        self._timer.stop()
        self.adsb_map.shutdown()
        stop_wav_file_playback()
        self.engine.shutdown()
        event.accept()
