# -*- coding: utf-8 -*-
"""Crisp HiDPI monochrome vector line icons (SF Symbols / Lucide aesthetic) drawn via QPainter."""

from functools import lru_cache
import math

from PyQt5 import QtCore, QtGui


@lru_cache(maxsize=256)
def make_icon(name: str, color: str = "#D1D1D6", size: int = 16) -> QtGui.QIcon:
    """Render a crisp 2x HiDPI monochrome linear vector icon in a 24x24 virtual canvas."""
    dpr = 2
    px = size * dpr
    pm = QtGui.QPixmap(px, px)
    pm.fill(QtCore.Qt.transparent)
    pm.setDevicePixelRatio(float(dpr))

    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    scale = size / 24.0
    p.scale(scale, scale)

    col = QtGui.QColor(color)
    pen = QtGui.QPen(col, 1.85, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)

    if name == "sidebar":
        p.drawRoundedRect(QtCore.QRectF(3.0, 4.5, 18.0, 15.0), 2.8, 2.8)
        p.drawLine(QtCore.QPointF(9.0, 4.8), QtCore.QPointF(9.0, 19.2))
        p.drawLine(QtCore.QPointF(5.4, 9.0), QtCore.QPointF(6.8, 9.0))
        p.drawLine(QtCore.QPointF(5.4, 12.0), QtCore.QPointF(6.8, 12.0))

    elif name == "play":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        path = QtGui.QPainterPath()
        path.moveTo(7.5, 5.2)
        path.lineTo(18.8, 12.0)
        path.lineTo(7.5, 18.8)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "stop":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(QtCore.QRectF(6.2, 6.2, 11.6, 11.6), 2.2, 2.2)

    elif name == "pause":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(QtCore.QRectF(6.5, 5.5, 3.8, 13.0), 1.3, 1.3)
        p.drawRoundedRect(QtCore.QRectF(13.7, 5.5, 3.8, 13.0), 1.3, 1.3)

    elif name == "radio":
        p.setBrush(col)
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 1.7, 1.7)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawArc(QtCore.QRectF(7.4, 7.4, 9.2, 9.2), 140 * 16, 80 * 16)
        p.drawArc(QtCore.QRectF(7.4, 7.4, 9.2, 9.2), -40 * 16, 80 * 16)
        p.drawArc(QtCore.QRectF(3.8, 3.8, 16.4, 16.4), 142 * 16, 76 * 16)
        p.drawArc(QtCore.QRectF(3.8, 3.8, 16.4, 16.4), -38 * 16, 76 * 16)

    elif name == "plane":
        path = QtGui.QPainterPath()
        pts = [
            (12.0, 3.2), (13.3, 7.2), (13.5, 9.6), (20.2, 13.4), (20.2, 15.2),
            (13.5, 13.2), (13.1, 17.2), (15.8, 19.2), (15.8, 20.5), (12.0, 19.4),
            (8.2, 20.5), (8.2, 19.2), (10.9, 17.2), (10.5, 13.2), (3.8, 15.2),
            (3.8, 13.4), (10.5, 9.6), (10.7, 7.2),
        ]
        path.moveTo(*pts[0])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawPath(path)

    elif name in ("star", "star_filled"):
        path = QtGui.QPainterPath()
        cx, cy, r_out, r_in = 12.0, 12.3, 8.6, 3.8
        for i in range(10):
            ang = math.radians(-90 + i * 36)
            r = r_out if i % 2 == 0 else r_in
            x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        path.closeSubpath()
        if name == "star_filled":
            p.setBrush(col)
        p.drawPath(path)

    elif name == "volume":
        path = QtGui.QPainterPath()
        path.moveTo(4.0, 9.4)
        path.lineTo(7.8, 9.4)
        path.lineTo(12.2, 5.6)
        path.lineTo(12.2, 18.4)
        path.lineTo(7.8, 14.6)
        path.lineTo(4.0, 14.6)
        path.closeSubpath()
        p.drawPath(path)
        p.drawArc(QtCore.QRectF(12.2, 8.4, 4.6, 7.2), -55 * 16, 110 * 16)
        p.drawArc(QtCore.QRectF(13.0, 5.6, 7.2, 12.8), -52 * 16, 104 * 16)

    elif name == "volume_mute":
        path = QtGui.QPainterPath()
        path.moveTo(3.8, 9.4)
        path.lineTo(7.5, 9.4)
        path.lineTo(11.8, 5.6)
        path.lineTo(11.8, 18.4)
        path.lineTo(7.5, 14.6)
        path.lineTo(3.8, 14.6)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QtCore.QPointF(15.2, 9.2), QtCore.QPointF(20.2, 14.8))
        p.drawLine(QtCore.QPointF(20.2, 9.2), QtCore.QPointF(15.2, 14.8))

    elif name == "folder":
        path = QtGui.QPainterPath()
        path.moveTo(3.5, 7.2)
        path.lineTo(3.5, 17.6)
        path.quadTo(3.5, 19.0, 5.0, 19.0)
        path.lineTo(19.0, 19.0)
        path.quadTo(20.5, 19.0, 20.5, 17.6)
        path.lineTo(20.5, 9.4)
        path.quadTo(20.5, 8.0, 19.0, 8.0)
        path.lineTo(11.8, 8.0)
        path.lineTo(9.8, 5.6)
        path.lineTo(5.0, 5.6)
        path.quadTo(3.5, 5.6, 3.5, 7.2)
        p.drawPath(path)

    elif name == "skip":
        path = QtGui.QPainterPath()
        path.moveTo(5.5, 6.2)
        path.lineTo(13.8, 12.0)
        path.lineTo(5.5, 17.8)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QtCore.QPointF(18.0, 6.0), QtCore.QPointF(18.0, 18.0))

    elif name == "ban":
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 8.2, 8.2)
        p.drawLine(QtCore.QPointF(6.4, 6.4), QtCore.QPointF(17.6, 17.6))

    elif name == "spectrum":
        path = QtGui.QPainterPath()
        pts = [
            (2.8, 16.2), (6.0, 16.2), (7.6, 12.0), (9.2, 16.0),
            (11.2, 15.8), (12.6, 5.8), (14.2, 15.8), (16.4, 14.0),
            (18.0, 16.2), (21.2, 16.2),
        ]
        path.moveTo(*pts[0])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        p.drawPath(path)

    elif name == "activity":
        p.drawLine(QtCore.QPointF(5.5, 18.5), QtCore.QPointF(5.5, 12.2))
        p.drawLine(QtCore.QPointF(10.0, 18.5), QtCore.QPointF(10.0, 6.2))
        p.drawLine(QtCore.QPointF(14.5, 18.5), QtCore.QPointF(14.5, 9.5))
        p.drawLine(QtCore.QPointF(19.0, 18.5), QtCore.QPointF(19.0, 14.0))

    elif name == "trash":
        p.drawLine(QtCore.QPointF(4.5, 6.8), QtCore.QPointF(19.5, 6.8))
        p.drawLine(QtCore.QPointF(9.2, 6.8), QtCore.QPointF(9.8, 4.5))
        p.drawLine(QtCore.QPointF(9.8, 4.5), QtCore.QPointF(14.2, 4.5))
        p.drawLine(QtCore.QPointF(14.2, 4.5), QtCore.QPointF(14.8, 6.8))
        path = QtGui.QPainterPath()
        path.moveTo(6.4, 6.8)
        path.lineTo(7.4, 18.5)
        path.quadTo(7.5, 19.6, 8.7, 19.6)
        path.lineTo(15.3, 19.6)
        path.quadTo(16.5, 19.6, 16.6, 18.5)
        path.lineTo(17.6, 6.8)
        p.drawPath(path)
        p.drawLine(QtCore.QPointF(10.2, 10.2), QtCore.QPointF(10.4, 16.2))
        p.drawLine(QtCore.QPointF(13.8, 10.2), QtCore.QPointF(13.6, 16.2))

    elif name == "record":
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 7.8, 7.8)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 3.6, 3.6)

    elif name == "dot":
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 4.6, 4.6)

    elif name == "broadcast":
        p.drawLine(QtCore.QPointF(12.0, 19.5), QtCore.QPointF(12.0, 11.5))
        p.setBrush(col)
        p.drawEllipse(QtCore.QPointF(12.0, 10.2), 1.6, 1.6)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawArc(QtCore.QRectF(7.2, 5.4, 9.6, 9.6), 30 * 16, 120 * 16)
        p.drawArc(QtCore.QRectF(4.0, 2.6, 16.0, 16.0), 35 * 16, 110 * 16)

    elif name == "import":
        p.drawLine(QtCore.QPointF(12.0, 4.5), QtCore.QPointF(12.0, 14.8))
        p.drawLine(QtCore.QPointF(8.4, 11.2), QtCore.QPointF(12.0, 14.8))
        p.drawLine(QtCore.QPointF(15.6, 11.2), QtCore.QPointF(12.0, 14.8))
        p.drawLine(QtCore.QPointF(4.8, 15.6), QtCore.QPointF(4.8, 18.8))
        p.drawLine(QtCore.QPointF(4.8, 18.8), QtCore.QPointF(19.2, 18.8))
        p.drawLine(QtCore.QPointF(19.2, 18.8), QtCore.QPointF(19.2, 15.6))

    elif name == "export":
        p.drawLine(QtCore.QPointF(12.0, 14.5), QtCore.QPointF(12.0, 4.5))
        p.drawLine(QtCore.QPointF(8.4, 8.1), QtCore.QPointF(12.0, 4.5))
        p.drawLine(QtCore.QPointF(15.6, 8.1), QtCore.QPointF(12.0, 4.5))
        p.drawLine(QtCore.QPointF(4.8, 15.2), QtCore.QPointF(4.8, 18.8))
        p.drawLine(QtCore.QPointF(4.8, 18.8), QtCore.QPointF(19.2, 18.8))
        p.drawLine(QtCore.QPointF(19.2, 18.8), QtCore.QPointF(19.2, 15.2))

    elif name == "merge":
        p.drawLine(QtCore.QPointF(6.5, 5.2), QtCore.QPointF(6.5, 18.8))
        p.drawLine(QtCore.QPointF(17.5, 5.2), QtCore.QPointF(17.5, 10.0))
        path = QtGui.QPainterPath()
        path.moveTo(17.5, 10.0)
        path.quadTo(17.5, 14.5, 12.0, 14.5)
        path.lineTo(6.5, 14.5)
        p.drawPath(path)
        p.drawEllipse(QtCore.QPointF(6.5, 5.2), 1.8, 1.8)
        p.drawEllipse(QtCore.QPointF(17.5, 5.2), 1.8, 1.8)
        p.drawEllipse(QtCore.QPointF(6.5, 18.8), 1.8, 1.8)

    elif name == "crosshair":
        p.drawEllipse(QtCore.QPointF(12.0, 12.0), 6.5, 6.5)
        p.drawLine(QtCore.QPointF(12.0, 3.0), QtCore.QPointF(12.0, 6.2))
        p.drawLine(QtCore.QPointF(12.0, 17.8), QtCore.QPointF(12.0, 21.0))
        p.drawLine(QtCore.QPointF(3.0, 12.0), QtCore.QPointF(6.2, 12.0))
        p.drawLine(QtCore.QPointF(17.8, 12.0), QtCore.QPointF(21.0, 12.0))

    elif name == "fit":
        # Four clean corner framing brackets
        p.drawLine(QtCore.QPointF(4.5, 8.8), QtCore.QPointF(4.5, 4.5))
        p.drawLine(QtCore.QPointF(4.5, 4.5), QtCore.QPointF(8.8, 4.5))
        p.drawLine(QtCore.QPointF(15.2, 4.5), QtCore.QPointF(19.5, 4.5))
        p.drawLine(QtCore.QPointF(19.5, 4.5), QtCore.QPointF(19.5, 8.8))
        p.drawLine(QtCore.QPointF(19.5, 15.2), QtCore.QPointF(19.5, 19.5))
        p.drawLine(QtCore.QPointF(19.5, 19.5), QtCore.QPointF(15.2, 19.5))
        p.drawLine(QtCore.QPointF(8.8, 19.5), QtCore.QPointF(4.5, 19.5))
        p.drawLine(QtCore.QPointF(4.5, 19.5), QtCore.QPointF(4.5, 15.2))

    elif name == "pin":
        path = QtGui.QPainterPath()
        path.moveTo(12.0, 20.5)
        path.cubicTo(6.5, 14.8, 5.5, 11.8, 5.5, 9.2)
        path.arcTo(QtCore.QRectF(5.5, 3.2, 13.0, 12.0), 180, -180)
        path.cubicTo(18.5, 11.8, 17.5, 14.8, 12.0, 20.5)
        p.drawPath(path)
        p.drawEllipse(QtCore.QPointF(12.0, 9.2), 2.2, 2.2)

    elif name == "refresh":
        p.drawArc(QtCore.QRectF(4.6, 4.6, 14.8, 14.8), 35 * 16, 290 * 16)
        p.drawLine(QtCore.QPointF(17.8, 4.8), QtCore.QPointF(18.6, 9.0))
        p.drawLine(QtCore.QPointF(18.6, 9.0), QtCore.QPointF(14.4, 8.8))

    elif name == "image":
        p.drawRoundedRect(QtCore.QRectF(3.8, 4.6, 16.4, 14.8), 2.4, 2.4)
        p.drawEllipse(QtCore.QPointF(8.6, 9.2), 1.4, 1.4)
        path = QtGui.QPainterPath()
        path.moveTo(4.6, 17.2)
        path.lineTo(10.0, 12.4)
        path.lineTo(13.2, 15.2)
        path.lineTo(16.2, 11.8)
        path.lineTo(19.6, 16.4)
        p.drawPath(path)

    elif name == "chevron_down":
        path = QtGui.QPainterPath()
        path.moveTo(6.5, 9.2)
        path.lineTo(12.0, 14.8)
        path.lineTo(17.5, 9.2)
        p.drawPath(path)

    elif name == "chevron_right":
        path = QtGui.QPainterPath()
        path.moveTo(9.2, 6.5)
        path.lineTo(14.8, 12.0)
        path.lineTo(9.2, 17.5)
        p.drawPath(path)

    p.end()
    return QtGui.QIcon(pm)
