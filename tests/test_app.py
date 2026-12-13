"""The real main window, headless, with a fake camera."""
import math
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMessageBox

import camera
import main
import measure as M
import synthetic as S


class FakeCap:
    """Delivers a dark rectangle on a bright background as fast as it is read."""
    hang = 0.0          # seconds the next read blocks (a stuck DirectShow read)

    def __init__(self):
        self.reads = 0

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def release(self):
        pass

    def read(self):
        if FakeCap.hang:
            time.sleep(FakeCap.hang)
        self.reads += 1
        f = np.full((480, 640, 3), 200, np.uint8)
        cv2.rectangle(f, (200, 150), (440, 330), (20, 20, 20), -1)
        return True, f


def pump(app, seconds):
    t = time.time()
    while time.time() - t < seconds:
        app.processEvents()


@pytest.fixture
def window(qapp, clean_settings, monkeypatch):
    caps = []
    monkeypatch.setattr(camera.CameraThread, "_open", lambda self: caps.append(FakeCap()) or caps[-1])
    FakeCap.hang = 0.0
    w = main.MainWindow()
    w.caps = caps
    w.show()
    pump(qapp, 0.5)
    yield w
    FakeCap.hang = 0.0
    w.close()


@pytest.fixture
def still_window(qapp, clean_settings, monkeypatch):
    """Main window without a camera, showing a fixed image."""
    monkeypatch.setattr(main.MainWindow, "start_camera", lambda self: None)
    w = main.MainWindow()
    w.resize(1500, 900)
    w.show()

    def show(g, ppm, crop=None):
        w.frame_shape = g.shape
        w.profile_key = "test"
        w.ppm = ppm
        w.profile.update(crop=crop)
        w.gray = g
        M.new_frame()
        w.view.set_region(w.crop_rect())
        w.view.set_frame(np.dstack([g] * 3).clip(0, 255).astype(np.uint8))
    w.show_image = show
    yield w
    w.close()


def click(app, view, screen_pos, button=Qt.LeftButton, double=False):
    first = QEvent.MouseButtonDblClick if double else QEvent.MouseButtonPress
    for t in (first, QEvent.MouseButtonRelease):
        app.sendEvent(view, QMouseEvent(t, screen_pos, screen_pos, button,
                                        button if t != QEvent.MouseButtonRelease else Qt.NoButton, Qt.NoModifier))


def test_slow_processing_drops_frames_instead_of_queueing(qapp, window):
    w = window
    calls = {"n": 0}
    orig = w.on_frame

    def slow():
        calls["n"] += 1
        time.sleep(0.05)
        orig()
    w.cam.frame_ready.disconnect()
    w.cam.frame_ready.connect(slow)
    reads0 = w.caps[-1].reads
    pump(qapp, 1.5)
    produced = w.caps[-1].reads - reads0
    assert 10 < calls["n"] < produced / 10
    assert w.frame_shape == (480, 640)


def test_camera_change_while_the_old_camera_hangs(qapp, window):
    w = window
    FakeCap.hang = 4.0
    pump(qapp, 0.2)
    old = w.cam
    w.change_camera(1)
    FakeCap.hang = 0.0
    assert w.cam is not old and old in w._retired_cams      # kept alive, not destroyed while running
    pump(qapp, 4.0)
    assert not w._retired_cams
    assert w.profile_key.startswith("cam1_")


def test_quick_second_click_is_not_lost(qapp, window):
    w, v = window, window.view
    w.set_tool("edge")
    click(qapp, v, v.to_screen((300, 152)))
    click(qapp, v, v.to_screen((380, 152)), double=True)
    assert len(w.measurements) == 1 and w.measurements[0].ok

    w.set_tool("points")
    w.act_snap.setChecked(False)
    click(qapp, v, v.to_screen((100, 100)))
    click(qapp, v, v.to_screen((150, 100)), double=True)
    click(qapp, v, v.to_screen((150, 140)))
    assert len(w.pending) == 3
    click(qapp, v, v.to_screen((150, 140)), double=True)    # double-click on the last point finishes
    assert len(w.measurements) == 2 and len(w.measurements[1].pts) == 3 and not w.pending


def test_click_to_select_and_show_hide(qapp, still_window):
    w = still_window
    w.show_image(S.part(), 25.7, list(S.PART_CLIP))
    w.auto_measure()
    w.view.repaint()
    qapp.processEvents()
    angle = next(m for m in w.measurements if m.kind == "Angle")
    click(qapp, w.view, angle._hit_rects[0].center())
    assert w.measurements[w.list.currentRow()] is angle
    click(qapp, w.view, w.view.to_screen((150, 200)))         # empty background
    assert w.list.currentRow() == -1

    w.kind_boxes["Edge"].setChecked(False)
    hidden = [w.list.isRowHidden(i) for i in range(w.list.count())]
    assert hidden == [m.kind == "Edge" for m in w.measurements]
    assert w.settings["hidden_kinds"] == ["Edge"]
    w.kind_boxes["Edge"].setChecked(True)


def test_calibration_dialog_shows_grid_and_applies(qapp, still_window, monkeypatch):
    w = still_window
    w.show_image(S.mm_paper(14, 5.0, W=960, H=700), 14.0)
    seen = {}

    def answer(parent, title, text):
        seen["overlay"] = w.grid_overlay is not None
        seen["text"] = text
        return QMessageBox.Yes
    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer))
    w.calibrate_paper()
    assert seen["overlay"] and "Apply this calibration?" in seen["text"]
    assert w.grid_overlay is None
    assert w.ppm == pytest.approx(14.0, rel=0.003) and w.profile["calibrated"]
