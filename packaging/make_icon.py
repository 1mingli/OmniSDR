# -*- coding: utf-8 -*-
"""Generate a clean macOS-style dark squircle multi-resolution Windows .ico for OmniSDR."""

from pathlib import Path
import struct

from PyQt5 import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
OUT_ICO = ROOT / "assets" / "omnisdr.ico"


def render_icon_png(size: int) -> bytes:
    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)

    s = float(size)
    m = s * 0.055
    rect = QtCore.QRectF(m, m, s - 2 * m, s - 2 * m)
    rad = s * 0.22

    # Dark obsidian macOS squircle surface
    bg = QtGui.QLinearGradient(0, rect.top(), 0, rect.bottom())
    bg.setColorAt(0.0, QtGui.QColor("#262933"))
    bg.setColorAt(1.0, QtGui.QColor("#111318"))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(bg)
    p.drawRoundedRect(rect, rad, rad)

    # Subtle top rim highlight
    rim = QtGui.QPen(QtGui.QColor(255, 255, 255, 36), max(1.0, s * 0.014))
    p.setPen(rim)
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRoundedRect(rect.adjusted(s * 0.008, s * 0.008, -s * 0.008, -s * 0.008), rad * 0.96, rad * 0.96)

    # Delicate horizontal baseline & subtle ambient glow beneath peak
    base_y = s * 0.68
    pts = [
        (0.17, 0.68), (0.29, 0.68), (0.35, 0.50), (0.41, 0.67),
        (0.45, 0.65), (0.50, 0.25), (0.55, 0.65), (0.59, 0.67),
        (0.65, 0.55), (0.71, 0.68), (0.83, 0.68),
    ]
    wave = QtGui.QPainterPath()
    wave.moveTo(pts[0][0] * s, pts[0][1] * s)
    for x, y in pts[1:]:
        wave.lineTo(x * s, y * s)

    fill_path = QtGui.QPainterPath(wave)
    fill_path.lineTo(0.83 * s, base_y)
    fill_path.lineTo(0.17 * s, base_y)
    fill_path.closeSubpath()
    fill_grad = QtGui.QLinearGradient(0, s * 0.25, 0, base_y)
    fill_grad.setColorAt(0.0, QtGui.QColor(10, 132, 255, 115))
    fill_grad.setColorAt(1.0, QtGui.QColor(10, 132, 255, 8))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(fill_grad)
    p.drawPath(fill_path)

    # Crisp sky-cyan spectrum line
    stroke = QtGui.QLinearGradient(0.17 * s, 0, 0.83 * s, 0)
    stroke.setColorAt(0.0, QtGui.QColor("#0A84FF"))
    stroke.setColorAt(0.5, QtGui.QColor("#64D2FF"))
    stroke.setColorAt(1.0, QtGui.QColor("#0A84FF"))
    pen = QtGui.QPen(QtGui.QBrush(stroke), max(1.6, s * 0.052), QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(wave)

    # Subtle red VFO marker dot at peak
    if size >= 24:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#FF453A"))
        r_dot = max(1.4, s * 0.036)
        p.drawEllipse(QtCore.QPointF(0.50 * s, 0.25 * s), r_dot, r_dot)

    p.end()
    ba = QtCore.QByteArray()
    buf = QtCore.QBuffer(ba)
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(ba)


def write_ico(out_path: Path, sizes=(16, 24, 32, 48, 64, 128, 256)):
    pngs = [(sz, render_icon_png(sz)) for sz in sizes]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = bytearray()
    payload = bytearray()
    for sz, data in pngs:
        b_sz = 0 if sz >= 256 else sz
        entries.extend(struct.pack("<BBBBHHII", b_sz, b_sz, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    write_ico(OUT_ICO)
    print(f"Generated {OUT_ICO} ({OUT_ICO.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
