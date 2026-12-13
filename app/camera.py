"""Camera capture thread (DirectShow)."""
from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class CameraThread(QThread):
    frame_ready = Signal(object)      # BGR np.ndarray
    status = Signal(str)

    def __init__(self, index: int, resolution=(1920, 1080), parent=None):
        super().__init__(parent)
        self.index = index
        self.resolution = tuple(resolution)
        self._running = True
        self._open_settings = False

    def stop(self):
        self._running = False
        self.wait(3000)

    def open_settings_dialog(self):
        self._open_settings = True

    def _open(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return None
        # request the exact native size: the driver then delivers uncompressed (YUY2) frames,
        # which keep edges free of JPEG artefacts
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        return cap

    def run(self):
        cap = self._open()
        if cap is None:
            self.status.emit(f"Camera {self.index} could not be opened")
            return
        ok, f = cap.read()
        if ok:
            got = (f.shape[1], f.shape[0])
            msg = f"Camera {self.index}: {got[0]}x{got[1]}"
            if got != self.resolution:
                msg += f"  (requested {self.resolution[0]}x{self.resolution[1]} is not supported)"
            self.status.emit(msg)
        fails = 0
        while self._running:
            if self._open_settings:
                self._open_settings = False
                cap.set(cv2.CAP_PROP_SETTINGS, 1)
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 20:
                    self.status.emit("Camera disconnected, retrying...")
                    cap.release()
                    time.sleep(1.0)
                    cap = self._open()
                    while cap is None and self._running:
                        time.sleep(1.0)
                        cap = self._open()
                    fails = 0
                else:
                    time.sleep(0.02)
                continue
            fails = 0
            self.frame_ready.emit(np.ascontiguousarray(frame))
        if cap is not None:
            cap.release()
