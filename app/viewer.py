"""Image view: keeps aspect ratio, zooms around the cursor, pans with the middle button."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


class ImageView(QWidget):
    mouse_pressed = Signal(object, object, object)    # full-frame point, button, modifiers
    mouse_moved = Signal(object)                      # full-frame point
    mouse_released = Signal(object, object)
    mouse_double = Signal(object, object, object)     # full-frame point, button, modifiers
    clicked = Signal(object)                          # left click without dragging in pan mode

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.qimage: QImage | None = None
        self.region = (0, 0, 1, 1)    # shown region of the full frame (x, y, w, h)
        self.zoom = 1.0
        self.center = None            # view centre in full-frame coords
        self._pan_from = None
        self.overlay = None           # callable(painter)
        self.cursor_pos = None        # last mouse position, full frame
        self.left_pans = False        # left button drags the view (pan tool)

    # ---------------------------------------------------------------- transform
    def set_region(self, region):
        if tuple(region) != tuple(self.region):
            self.region = tuple(region)
            self.fit()

    def fit(self):
        self.zoom = 1.0
        x, y, w, h = self.region
        self.center = (x + w / 2, y + h / 2)
        self.update()

    def scale(self):
        _, _, w, h = self.region
        return min(self.width() / w, self.height() / h) * self.zoom

    def to_screen(self, p) -> QPointF:
        s = self.scale()
        return QPointF((p[0] - self.center[0]) * s + self.width() / 2,
                       (p[1] - self.center[1]) * s + self.height() / 2)

    def to_image(self, q: QPointF):
        s = self.scale()
        return ((q.x() - self.width() / 2) / s + self.center[0],
                (q.y() - self.height() / 2) / s + self.center[1])

    def _clamp_center(self):
        x, y, w, h = self.region
        cx = min(max(self.center[0], x), x + w)
        cy = min(max(self.center[1], y), y + h)
        self.center = (cx, cy)

    # ---------------------------------------------------------------- image
    def set_frame(self, bgr: np.ndarray):
        x, y, w, h = self.region
        sub = np.ascontiguousarray(bgr[y:y + h, x:x + w, ::-1])
        self.qimage = QImage(sub.data, sub.shape[1], sub.shape[0], sub.strides[0],
                             QImage.Format_RGB888).copy()
        if self.center is None:
            self.fit()
        self.update()

    # ---------------------------------------------------------------- painting
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        if self.qimage is None or self.center is None:
            p.setPen(QColor(200, 200, 200))
            p.drawText(self.rect(), Qt.AlignCenter, "Waiting for camera...")
            return
        x, y, w, h = self.region
        # pixel i covers [i-0.5, i+0.5): pixel centres sit on integer coordinates
        tl = self.to_screen((x - 0.5, y - 0.5))
        br = self.to_screen((x + w - 0.5, y + h - 0.5))
        s = self.scale()
        p.setRenderHint(QPainter.SmoothPixmapTransform, s < 1.0)
        p.drawImage(QRectF(tl, br), self.qimage)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.overlay:
            self.overlay(p)
        p.end()

    # ---------------------------------------------------------------- mouse
    def wheelEvent(self, ev):
        if self.center is None:
            return
        pos = ev.position()
        before = self.to_image(pos)
        f = 1.25 if ev.angleDelta().y() > 0 else 1 / 1.25
        self.zoom = min(max(self.zoom * f, 1.0), 40.0)
        after = self.to_image(pos)
        self.center = (self.center[0] + before[0] - after[0], self.center[1] + before[1] - after[1])
        if self.zoom == 1.0:
            x, y, w, h = self.region
            self.center = (x + w / 2, y + h / 2)
        self._clamp_center()
        self.update()

    def mousePressEvent(self, ev):
        if self.center is None:
            return
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and self.left_pans):
            self._pan_from = (ev.position(), self.center, ev.button())
            self.setCursor(Qt.ClosedHandCursor)
            return
        self.mouse_pressed.emit(self.to_image(ev.position()), ev.button(), ev.modifiers())

    def mouseMoveEvent(self, ev):
        if self.center is None:
            return
        if self._pan_from is not None:
            start, c0, _ = self._pan_from
            s = self.scale()
            d = ev.position() - start
            self.center = (c0[0] - d.x() / s, c0[1] - d.y() / s)
            self._clamp_center()
            self.update()
            return
        self.cursor_pos = self.to_image(ev.position())
        self.mouse_moved.emit(self.cursor_pos)

    def mouseReleaseEvent(self, ev):
        if self._pan_from is not None and ev.button() == self._pan_from[2]:
            start = self._pan_from[0]
            self._pan_from = None
            d = ev.position() - start
            if ev.button() == Qt.LeftButton and abs(d.x()) + abs(d.y()) < 4:
                self.clicked.emit(self.to_image(ev.position()))
            self.setCursor(Qt.OpenHandCursor if self.left_pans else Qt.CrossCursor)
            return
        if self.center is not None:
            self.mouse_released.emit(self.to_image(ev.position()), ev.button())

    def mouseDoubleClickEvent(self, ev):
        # Qt delivers the second press of a quick click pair only here, not as a press:
        # forward it so no click gets lost
        if ev.button() == Qt.MiddleButton:
            self.fit()
            return
        if self.center is None:
            return
        if ev.button() == Qt.LeftButton and self.left_pans:
            self.mousePressEvent(ev)
            return
        self.mouse_double.emit(self.to_image(ev.position()), ev.button(), ev.modifiers())

    def resizeEvent(self, ev):
        self.update()
