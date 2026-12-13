"""Generates icon.ico (run at build time)."""
import os
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen

app = QGuiApplication(sys.argv)
S = 256
img = QImage(S, S, QImage.Format_ARGB32)
img.fill(Qt.transparent)
p = QPainter(img)
p.setRenderHint(QPainter.Antialiasing)
p.setBrush(QColor(32, 50, 74))
p.setPen(Qt.NoPen)
p.drawRoundedRect(QRectF(8, 8, 240, 240), 40, 40)
p.setBrush(QColor(220, 245, 255))
p.drawEllipse(QRectF(36, 36, 184, 184))
# cutter silhouette with a rounded corner
p.setBrush(QColor(20, 20, 24))
p.drawRoundedRect(QRectF(98, 20, 60, 160), 22, 22)
p.drawRect(QRectF(98, 20, 60, 60))
pen = QPen(QColor(0, 200, 60), 10)
p.setPen(pen)
p.setBrush(Qt.NoBrush)
p.drawArc(QRectF(98, 136, 44, 44), 180 * 16, 90 * 16)
pen = QPen(QColor(255, 210, 0), 6)
p.setPen(pen)
p.drawLine(QPointF(40, 128), QPointF(216, 128))
p.end()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.ico")
img.save(out)
print("written", out)
