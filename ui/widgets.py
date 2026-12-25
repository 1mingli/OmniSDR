# -*- coding: utf-8 -*-
"""Custom macOS-inspired Qt5 widgets and style proxy for OmniSDR:
  1. MacDarkProxyStyle: Crisp rounded checkboxes with vector checkmark & clean ComboBox/SpinBox chevrons.
  2. FrequencyDisplayWidget: 12-digit GGG.MMM.KKK.HHH tabular monospace interactive frequency selector.
  3. CollapsibleSection: Unified macOS Inspector disclosure card with vector chevron.
  4. SpectrumViewBox: Fixed-axis interactive spectrum click-to-tune ViewBox.
"""

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from ui.icons import make_icon

MONO_FONT_FAMILIES = ("Cascadia Mono", "Roboto Mono", "Consolas", "Courier New")
SANS_FONT_FAMILIES = ("Segoe UI", "Microsoft YaHei UI")


def pick_mono_family() -> str:
    db = QtGui.QFontDatabase()
    avail = set(db.families())
    for fam in MONO_FONT_FAMILIES:
        if fam in avail:
            return fam
    return "Consolas"


def make_mono_font(point_size: int = 10, bold: bool = False) -> QtGui.QFont:
    f = QtGui.QFont(pick_mono_family(), point_size)
    if bold:
        f.setWeight(QtGui.QFont.DemiBold)
    f.setStyleHint(QtGui.QFont.Monospace)
    return f


def apply_macos_dark_palette(app: QtWidgets.QApplication):
    """Apply a cohesive dark QPalette globally so native popups, menus, and dialogs never flash white."""
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor("#1C1D21"))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#E5E5EA"))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor("#16171B"))
    pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor("#1D1F25"))
    pal.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor("#24262E"))
    pal.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor("#F2F2F7"))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor("#F2F2F7"))
    pal.setColor(QtGui.QPalette.Button, QtGui.QColor("#2B2D35"))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor("#E5E5EA"))
    pal.setColor(QtGui.QPalette.BrightText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor("#0A84FF"))
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.Light, QtGui.QColor("#383B45"))
    pal.setColor(QtGui.QPalette.Mid, QtGui.QColor("#282A32"))
    pal.setColor(QtGui.QPalette.Dark, QtGui.QColor("#141518"))
    pal.setColor(QtGui.QPalette.Shadow, QtGui.QColor("#0A0B0E"))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor("#5C5E66"))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor("#5C5E66"))
    app.setPalette(pal)


def style_combobox_popup(cb: QtWidgets.QComboBox):
    """Eliminate Qt5 Windows white rectangular popup backing behind rounded dark QComboBox menus."""
    cb.setItemDelegate(QtWidgets.QStyledItemDelegate(cb))
    view = cb.view()
    if view is None:
        return
    view.setFrameShape(QtWidgets.QFrame.NoFrame)
    view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
    popup = view.window()
    if popup is not None and popup is not cb.window():
        popup.setWindowFlags(
            popup.windowFlags()
            | QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.NoDropShadowWindowHint
        )
        popup.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        popup.setAutoFillBackground(False)
        popup.setStyleSheet("background: transparent; border: none;")


class ComboChevronFilter(QtCore.QObject):
    """Paints a crisp macOS-style monochrome chevron on QSS-styled QComboBoxes without external assets."""

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Paint and isinstance(obj, QtWidgets.QComboBox):
            # Let QComboBox paint itself first, then overlay a crisp vector chevron
            obj.removeEventFilter(self)
            obj.event(event)
            obj.installEventFilter(self)
            p = QtGui.QPainter(obj)
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
            cx = obj.width() - 12.0
            cy = obj.height() * 0.5
            col = QtGui.QColor("#8E8E93") if obj.isEnabled() else QtGui.QColor("#52545C")
            p.setPen(QtGui.QPen(col, 1.45, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
            path = QtGui.QPainterPath()
            path.moveTo(cx - 3.3, cy - 1.4)
            path.lineTo(cx, cy + 1.9)
            path.lineTo(cx + 3.3, cy - 1.4)
            p.drawPath(path)
            p.end()
            return True
        return False


class MacDarkProxyStyle(QtWidgets.QProxyStyle):
    """Refines Qt Fusion controls into authentic macOS Dark Pro checkboxes and dropdown chevrons."""

    def drawPrimitive(self, element, option, painter, widget=None):
        if element == QtWidgets.QStyle.PE_IndicatorCheckBox:
            painter.save()
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            r = QtCore.QRectF(option.rect).adjusted(1.5, 1.5, -1.5, -1.5)
            side = min(r.width(), r.height(), 14.0)
            box = QtCore.QRectF(
                r.center().x() - side * 0.5,
                r.center().y() - side * 0.5,
                side,
                side,
            )
            checked = bool(option.state & QtWidgets.QStyle.State_On)
            hover = bool(option.state & QtWidgets.QStyle.State_MouseOver)
            enabled = bool(option.state & QtWidgets.QStyle.State_Enabled)

            if checked:
                fill = QtGui.QColor("#0A84FF") if enabled else QtGui.QColor("#385675")
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(fill)
                painter.drawRoundedRect(box, 3.6, 3.6)
                # Crisp vector checkmark
                pen = QtGui.QPen(QtGui.QColor("#FFFFFF"), 1.75, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
                painter.setPen(pen)
                path = QtGui.QPainterPath()
                path.moveTo(box.left() + side * 0.24, box.top() + side * 0.52)
                path.lineTo(box.left() + side * 0.43, box.top() + side * 0.72)
                path.lineTo(box.left() + side * 0.77, box.top() + side * 0.30)
                painter.drawPath(path)
            else:
                painter.setBrush(QtGui.QColor("#16171B"))
                bd = QtGui.QColor("#5C606C") if hover else QtGui.QColor("#3C3F48")
                painter.setPen(QtGui.QPen(bd, 1.1))
                painter.drawRoundedRect(box, 3.6, 3.6)
            painter.restore()
            return

        if element in (
            QtWidgets.QStyle.PE_IndicatorArrowDown,
            QtWidgets.QStyle.PE_IndicatorArrowUp,
        ):
            painter.save()
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
            cx = option.rect.center().x()
            cy = option.rect.center().y()
            enabled = bool(option.state & QtWidgets.QStyle.State_Enabled)
            col = QtGui.QColor("#98989F") if enabled else QtGui.QColor("#55575E")
            pen = QtGui.QPen(col, 1.45, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            painter.setPen(pen)
            path = QtGui.QPainterPath()
            if element == QtWidgets.QStyle.PE_IndicatorArrowDown:
                path.moveTo(cx - 3.2, cy - 1.4)
                path.lineTo(cx, cy + 1.8)
                path.lineTo(cx + 3.2, cy - 1.4)
            else:
                path.moveTo(cx - 3.2, cy + 1.4)
                path.lineTo(cx, cy - 1.8)
                path.lineTo(cx + 3.2, cy + 1.4)
            painter.drawPath(path)
            painter.restore()
            return

        super().drawPrimitive(element, option, painter, widget)

    def drawComplexControl(self, control, option, painter, widget=None):
        super().drawComplexControl(control, option, painter, widget)
        if control == QtWidgets.QStyle.CC_ComboBox:
            ar = self.subControlRect(QtWidgets.QStyle.CC_ComboBox, option, QtWidgets.QStyle.SC_ComboBoxArrow, widget)
            if ar.isValid():
                painter.save()
                painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
                cx = ar.center().x()
                cy = ar.center().y()
                enabled = bool(option.state & QtWidgets.QStyle.State_Enabled)
                col = QtGui.QColor("#98989F") if enabled else QtGui.QColor("#55575E")
                painter.setPen(QtGui.QPen(col, 1.45, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin))
                path = QtGui.QPainterPath()
                path.moveTo(cx - 3.4, cy - 1.4)
                path.lineTo(cx, cy + 2.0)
                path.lineTo(cx + 3.4, cy - 1.4)
                painter.drawPath(path)
                painter.restore()


class FrequencyDisplayWidget(QtWidgets.QWidget):
    """12-digit tabular monospace frequency selector with 3-digit dot grouping."""

    frequencyChanged = QtCore.pyqtSignal(int)

    MIN_HZ = 24_000_000
    MAX_HZ = 1_764_000_000

    def __init__(self, initial_hz: int = 438_475_000, parent=None):
        super().__init__(parent)
        self._freq_hz = int(max(self.MIN_HZ, min(self.MAX_HZ, initial_hz)))
        self._hover_idx = -1
        self._hover_upper = True
        self._selected_idx = -1
        self._digit_rects: list[QtCore.QRectF] = [QtCore.QRectF() for _ in range(12)]

        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFixedHeight(44)
        self.setMinimumWidth(308)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip("逐位调频：点击上下半区或滚动滚轮微调，右键向右归零")

        self._font = make_mono_font(23, bold=True)

    @property
    def frequency_hz(self) -> int:
        return self._freq_hz

    def set_frequency_hz(self, hz: int, emit_signal: bool = False):
        clamped = int(max(self.MIN_HZ, min(self.MAX_HZ, round(hz))))
        if clamped != self._freq_hz:
            self._freq_hz = clamped
            self.update()
            if emit_signal:
                self.frequencyChanged.emit(self._freq_hz)

    def _step_digit(self, idx: int, delta: int):
        if 0 <= idx < 12:
            step = 10 ** (11 - idx)
            self.set_frequency_hz(self._freq_hz + delta * step, emit_signal=True)

    def _zero_from_digit(self, idx: int):
        if 0 <= idx < 12:
            unit = 10 ** (12 - idx)
            self.set_frequency_hz((self._freq_hz // unit) * unit, emit_signal=True)

    def sizeHint(self) -> QtCore.QSize:
        fm = QtGui.QFontMetrics(self._font)
        cw = fm.horizontalAdvance("0")
        dw = fm.horizontalAdvance(".")
        w = 12 * (cw + 2) + 3 * (dw + 2) + 28
        return QtCore.QSize(w, 44)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)

        bg_rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(QtGui.QColor("#141519"))
        bd_col = QtGui.QColor("#0A84FF") if self.hasFocus() else QtGui.QColor("#2E3038")
        painter.setPen(QtGui.QPen(bd_col, 1.0))
        painter.drawRoundedRect(bg_rect, 8.0, 8.0)

        painter.setFont(self._font)
        fm = QtGui.QFontMetrics(self._font)
        cw = fm.horizontalAdvance("0")
        dw = fm.horizontalAdvance(".")
        ch = fm.height()
        total_w = 12 * (cw + 2) + 3 * (dw + 2)
        x = (self.width() - total_w) / 2.0
        y_top = (self.height() - ch) / 2.0

        digits_str = f"{self._freq_hz:012d}"
        first_nz = 0
        while first_nz < 11 and digits_str[first_nz] == "0":
            first_nz += 1

        for i in range(12):
            rect = QtCore.QRectF(x, y_top, cw + 2, ch)
            self._digit_rects[i] = rect

            if i == self._hover_idx:
                half_h = rect.height() / 2.0
                if self._hover_upper:
                    hl = QtCore.QRectF(rect.left(), rect.top() + 1, rect.width(), half_h - 1)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QColor(255, 69, 58, 72))
                    painter.drawRoundedRect(hl, 3.0, 3.0)
                else:
                    hl = QtCore.QRectF(rect.left(), rect.top() + half_h, rect.width(), half_h - 1)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QColor(10, 132, 255, 84))
                    painter.drawRoundedRect(hl, 3.0, 3.0)

            if i == self._selected_idx and self.hasFocus():
                painter.setPen(QtGui.QPen(QtGui.QColor("#5AC8FA"), 1.0))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawRoundedRect(rect.adjusted(0, 1, 0, -1), 3.0, 3.0)

            color = QtGui.QColor("#484A52") if i < first_nz else QtGui.QColor("#F5F5F7")
            painter.setPen(color)
            painter.drawText(rect, QtCore.Qt.AlignCenter, digits_str[i])
            x += cw + 2

            if i in (2, 5, 8):
                dot_rect = QtCore.QRectF(x, y_top, dw + 2, ch)
                dot_col = QtGui.QColor("#484A52") if (i + 1) <= first_nz else QtGui.QColor("#7C7F89")
                painter.setPen(dot_col)
                painter.drawText(dot_rect, QtCore.Qt.AlignCenter, ".")
                x += dw + 2

        painter.end()

    def _hit_test(self, pos: QtCore.QPoint) -> tuple[int, bool]:
        for i, r in enumerate(self._digit_rects):
            if r.contains(pos):
                return i, pos.y() < (r.top() + r.height() / 2.0)
        return -1, True

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        idx, upper = self._hit_test(event.pos())
        if idx != self._hover_idx or upper != self._hover_upper:
            self._hover_idx = idx
            self._hover_upper = upper
            self.update()

    def leaveEvent(self, event: QtCore.QEvent):
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        idx, upper = self._hit_test(event.pos())
        if idx >= 0:
            self._selected_idx = idx
            if event.button() == QtCore.Qt.LeftButton:
                self._step_digit(idx, +1 if upper else -1)
            elif event.button() == QtCore.Qt.RightButton:
                self._zero_from_digit(idx)
            self.update()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent):
        idx, upper = self._hit_test(event.pos())
        if idx >= 0 and event.button() == QtCore.Qt.LeftButton:
            self._selected_idx = idx
            self._step_digit(idx, +1 if upper else -1)
            self.update()
        event.accept()

    def wheelEvent(self, event: QtGui.QWheelEvent):
        idx, _ = self._hit_test(event.pos())
        if idx < 0:
            idx = self._selected_idx if self._selected_idx >= 0 else 7
        delta = 1 if event.angleDelta().y() > 0 else -1
        self._step_digit(idx, delta)
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        if self._selected_idx < 0:
            self._selected_idx = 5
        key = event.key()
        if key == QtCore.Qt.Key_Left:
            self._selected_idx = max(0, self._selected_idx - 1)
            self.update()
        elif key == QtCore.Qt.Key_Right:
            self._selected_idx = min(11, self._selected_idx + 1)
            self.update()
        elif key == QtCore.Qt.Key_Up:
            self._step_digit(self._selected_idx, +1)
        elif key == QtCore.Qt.Key_Down:
            self._step_digit(self._selected_idx, -1)
        elif QtCore.Qt.Key_0 <= key <= QtCore.Qt.Key_9:
            d_val = key - QtCore.Qt.Key_0
            s = list(f"{self._freq_hz:012d}")
            s[self._selected_idx] = str(d_val)
            self.set_frequency_hz(int("".join(s)), emit_signal=True)
            self._selected_idx = min(11, self._selected_idx + 1)
            self.update()
        else:
            super().keyPressEvent(event)


class CollapsibleSection(QtWidgets.QFrame):
    """Unified macOS Inspector collapsible card with monochrome disclosure chevron."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.setObjectName("sectionCard")
        self._title = title
        self._expanded = expanded

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.header_btn = QtWidgets.QPushButton(title)
        self.header_btn.setCheckable(True)
        self.header_btn.setChecked(expanded)
        self.header_btn.setObjectName("sectionHeader")
        self.header_btn.setFixedHeight(32)
        self.header_btn.setIconSize(QtCore.QSize(13, 13))
        self.header_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.header_btn.clicked.connect(self._on_toggle)
        lay.addWidget(self.header_btn)

        self._divider = QtWidgets.QFrame()
        self._divider.setFixedHeight(1)
        self._divider.setStyleSheet("background: #2C2E36; border: none;")
        self._divider.setVisible(expanded)
        lay.addWidget(self._divider)

        self.body = QtWidgets.QWidget()
        self.body.setObjectName("sectionBody")
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 10, 10, 10)
        self.body_layout.setSpacing(8)
        self.body.setVisible(expanded)
        lay.addWidget(self.body)

        self._refresh_header()

    def _refresh_header(self):
        icon_name = "chevron_down" if self._expanded else "chevron_right"
        self.header_btn.setIcon(make_icon(icon_name, "#8E8E93", 13))

    def _on_toggle(self, checked: bool):
        self._expanded = checked
        self._divider.setVisible(checked)
        self.body.setVisible(checked)
        self._refresh_header()

    def add_widget(self, w: QtWidgets.QWidget):
        self.body_layout.addWidget(w)

    def add_layout(self, l: QtWidgets.QLayout):
        self.body_layout.addLayout(l)


class SpectrumViewBox(pg.ViewBox):
    """Fixed-axis ViewBox for FFT Spectrum: left-click tunes VFO."""

    freqClicked = QtCore.pyqtSignal(float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseEnabled(x=False, y=False)

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            pt = self.mapSceneToView(ev.scenePos())
            self.freqClicked.emit(float(pt.x()))
            ev.accept()
            return
        super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        ev.ignore()

    def wheelEvent(self, ev, axis=None):
        ev.ignore()
