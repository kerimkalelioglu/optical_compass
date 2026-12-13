"""Optical Compass - digital profile projector for checking ground carbide cutters."""
from __future__ import annotations

import copy
import datetime
import json
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QDockWidget, QHBoxLayout, QInputDialog,
                               QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

import measure as M
import vision as V
from camera import CameraThread
from viewer import ImageView

APP_NAME = "Optical Compass"
APP_VERSION = "1.0.2"
SETTINGS_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "OpticalCompass")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")

DEFAULTS = {
    "camera": 0,
    "resolution": [1920, 1080],
    "averaging": 4,
    "crosshair": True,
    "snap": True,
    "hidden_kinds": [],         # measurement types not shown (Edge, Angle, Radius, Distance, Points)
    # calibration and crop are kept per camera + resolution ("cam0_1920x1080")
    "profiles": {},
}
RESOLUTIONS = [(640, 480), (1280, 720), (1280, 800), (1920, 1080)]
DEFAULT_PPM = 14.0

TOOL_HELP = {
    "select": "Choose a measuring tool, or press A to measure everything automatically.   "
              "Click a measurement to select it (Esc: deselect)   •   Mouse wheel: zoom   •   "
              "Drag (or middle button): pan   •   Middle double-click / F: fit to window",
    "points": "POINTS: click points on the profile (distances and angles between them). "
              "Snaps to the edge – hold Ctrl to place freely. Right-click, double-click or Enter to finish.",
    "edge": "EDGE: click 2 points along one straight edge, away from corners.",
    "angle": "ANGLE: click 2 points along the first straight edge, then 2 points along the second edge.",
    "distance": "DISTANCE: click 2 points along the first straight edge, then 2 points along the "
                "opposite edge.",
    "radius": "RADIUS: click 3 points on the rounded edge – start, middle, end. Stay inside the arc, "
              "slightly away from where it meets the straight edges.",
    "cal2": "CALIBRATION: click two points a known distance apart (snaps to edges).",
    "crop": "CROP: drag a rectangle around the back-lit area.",
}


def new_profile():
    return {"px_per_mm": DEFAULT_PPM, "calibrated": False, "cal_info": "", "crop": None}


def _clean_profile(p):
    """A calibration profile with every field present and sane (a damaged one is reset field by field)."""
    out = new_profile()
    if not isinstance(p, dict):
        return out
    try:
        ppm = float(p.get("px_per_mm"))
        if math.isfinite(ppm) and ppm > 0:
            out["px_per_mm"] = ppm
            out["calibrated"] = bool(p.get("calibrated", False))
            out["cal_info"] = str(p.get("cal_info", ""))
    except (TypeError, ValueError):
        pass
    c = p.get("crop")
    if (isinstance(c, (list, tuple)) and len(c) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in c) and c[2] > 0 and c[3] > 0):
        out["crop"] = [int(v) for v in c]
    return out


def _clean_settings(s):
    """Every setting present and of the right type; anything unusable falls back to its default."""
    out = copy.deepcopy(DEFAULTS)
    def as_int(v, lo, hi):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi and v == int(v)
    if as_int(s.get("camera"), 0, 9):
        out["camera"] = int(s["camera"])
    r = s.get("resolution")
    if isinstance(r, (list, tuple)) and len(r) == 2 and all(as_int(v, 1, 20000) for v in r):
        out["resolution"] = [int(r[0]), int(r[1])]
    if as_int(s.get("averaging"), 1, 64):
        out["averaging"] = int(s["averaging"])
    for k in ("crosshair", "snap"):
        if isinstance(s.get(k), bool):
            out[k] = s[k]
    h = s.get("hidden_kinds")
    if isinstance(h, list):
        out["hidden_kinds"] = [k for k in h if isinstance(k, str)]
    profs = s.get("profiles")
    if isinstance(profs, dict):
        out["profiles"] = {str(k): _clean_profile(v) for k, v in profs.items()}
    return out


def load_settings():
    s = {}
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            s = json.load(f)
        if not isinstance(s, dict):
            raise ValueError("not a settings object")
    except FileNotFoundError:
        s = {}
    except (OSError, ValueError):
        # unreadable: keep the damaged file for reference instead of silently overwriting it
        try:
            os.replace(SETTINGS_FILE, SETTINGS_FILE + ".damaged")
        except OSError:
            pass
        s = {}
    # settings of version 1.0 (single camera, 1280x800) -> profile
    if "px_per_mm" in s:
        profs = s.get("profiles") if isinstance(s.get("profiles"), dict) else {}
        profs.setdefault(f"cam{s.get('camera', 0)}_1280x800", {
            "px_per_mm": s.get("px_per_mm", DEFAULT_PPM),
            "calibrated": s.get("calibrated", False),
            "cal_info": s.get("cal_info", ""),
            "crop": s.get("crop"),
        })
        s["profiles"] = profs
        s["averaging"] = DEFAULTS["averaging"]      # 1080p delivers ~6 fps: keep the lag short
    return _clean_settings(s)


def save_settings(s):
    # write a temporary file and swap it in: a crash or power cut while saving never leaves
    # a half-written settings file behind
    try:
        os.makedirs(SETTINGS_DIR, exist_ok=True)
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        os.replace(tmp, SETTINGS_FILE)
    except OSError:
        pass


def resource_path(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


class FrameAverager:
    """Running mean of the last n grey frames (reduces sensor noise for sub-pixel edges)."""

    def __init__(self, n):
        self.n = n
        self.buf = deque()
        self.sum = None

    def reset(self):
        self.buf.clear()
        self.sum = None

    def add(self, g):
        if self.sum is None or self.sum.shape != g.shape:
            self.reset()
            self.sum = np.zeros(g.shape, np.float64)
        self.buf.append(g)
        self.sum += g
        while len(self.buf) > self.n:
            self.sum -= self.buf.popleft()

    def mean(self):
        return (self.sum / len(self.buf)).astype(np.float32)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.ppm = DEFAULT_PPM
        self.profile_key = None
        self.profile = new_profile()
        self.averager = FrameAverager(int(self.settings["averaging"]))
        self.gray = None
        self.frame_shape = None
        self.frozen = False
        self.tool = "select"
        self.pending = []
        self._last_click = None
        self.crop_drag = None
        self.measurements: list[M.Measurement] = []
        self.counter = 0
        self.cam: CameraThread | None = None
        self._retired_cams: list[CameraThread] = []
        self.frame_times = deque(maxlen=30)
        self.auto_crop_pending = False
        self.grid_overlay = None        # (GridResult, (x, y, w, h) of the analysed area) while confirming

        self.setWindowTitle(APP_NAME)
        icon_file = resource_path("icon.ico")
        if os.path.exists(icon_file):
            self.setWindowIcon(QIcon(icon_file))
        self.resize(1400, 900)

        self.view = ImageView()
        self.view.overlay = self.draw_overlay
        self.view.mouse_pressed.connect(self.on_press)
        self.view.mouse_moved.connect(self.on_move)
        self.view.mouse_released.connect(self.on_release)
        self.view.mouse_double.connect(self.on_double)
        self.view.clicked.connect(self.on_view_click)
        self.setCentralWidget(self.view)

        self._build_panel()
        self._build_actions()
        self._build_status()
        self.set_tool("select")
        self.start_camera()

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.refresh_panel)
        self.ui_timer.start(250)

    # ================================================================== UI
    def _build_panel(self):
        dock = QDockWidget("Measurements", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable)
        w = QWidget()
        lay = QVBoxLayout(w)
        self.help_label = QLabel()
        self.help_label.setWordWrap(True)
        self.help_label.setStyleSheet("background:#20324a;color:#e8f0ff;padding:8px;border-radius:4px;")
        lay.addWidget(self.help_label)
        show = QHBoxLayout()
        show.setSpacing(10)
        show.addWidget(QLabel("Show:"))
        self.kind_boxes = {}
        hidden = set(self.settings.get("hidden_kinds", []))
        for kind, (label, col) in M.KINDS.items():
            cb = QCheckBox(label)
            cb.setChecked(kind not in hidden)
            c = col.darker(135)
            cb.setStyleSheet(f"QCheckBox {{ color: rgb({c.red()},{c.green()},{c.blue()}); font-weight: bold; }}")
            cb.toggled.connect(self.apply_visibility)
            show.addWidget(cb)
            self.kind_boxes[kind] = cb
        show.addStretch(1)
        lay.addLayout(show)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda _: (self.refresh_panel(), self.view.update()))
        lay.addWidget(self.list, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setStyleSheet("font-size:12pt;padding:6px;background:#f4f4f4;border:1px solid #ccc;")
        self.details.setMinimumHeight(140)
        self.details.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lay.addWidget(self.details)
        row = QHBoxLayout()
        b1 = QPushButton("Delete selected")
        b1.clicked.connect(self.delete_selected)
        b2 = QPushButton("Clear all")
        b2.clicked.connect(self.clear_all)
        row.addWidget(b1)
        row.addWidget(b2)
        lay.addLayout(row)
        w.setMinimumWidth(340)
        dock.setWidget(w)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _build_actions(self):
        tb = self.addToolBar("Tools")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.tool_group = QActionGroup(self)
        self.tool_actions = {}
        for key, text, sc in [("select", "Pan / Select", "Esc"),
                              ("points", "1  Points", "1"),
                              ("edge", "2  Edge", "2"),
                              ("angle", "3  Angle", "3"),
                              ("distance", "4  Distance", "4"),
                              ("radius", "5  Radius", "5")]:
            a = QAction(text, self, checkable=True)
            if sc != "Esc":
                a.setShortcut(QKeySequence(sc))
            a.triggered.connect(lambda _=False, k=key: self.set_tool(k))
            self.tool_group.addAction(a)
            tb.addAction(a)
            self.tool_actions[key] = a
        tb.addSeparator()
        act_auto = QAction("Auto measure (A)", self)
        act_auto.setShortcut(QKeySequence("A"))
        act_auto.setToolTip("Find and measure every edge, angle, radius and distance in view")
        act_auto.triggered.connect(self.auto_measure)
        tb.addAction(act_auto)
        tb.addSeparator()
        self.act_snap = QAction("Snap to edge", self, checkable=True)
        self.act_snap.setChecked(bool(self.settings["snap"]))
        self.act_snap.toggled.connect(lambda v: self._set("snap", v))
        tb.addAction(self.act_snap)
        self.act_freeze = QAction("Freeze (Space)", self, checkable=True)
        self.act_freeze.setShortcut(QKeySequence(Qt.Key_Space))
        self.act_freeze.toggled.connect(self.set_frozen)
        tb.addAction(self.act_freeze)
        act_fit = QAction("Fit view (F)", self)
        act_fit.setShortcut(QKeySequence("F"))
        act_fit.triggered.connect(self.view.fit)
        tb.addAction(act_fit)

        mb = self.menuBar()
        # --- Calibration
        mc = mb.addMenu("&Calibration")
        a = mc.addAction("Calibrate with millimetre paper...")
        a.triggered.connect(self.calibrate_paper)
        a = mc.addAction("Calibrate with two points...")
        a.triggered.connect(lambda: self.set_tool("cal2"))
        a = mc.addAction("Enter scale manually...")
        a.triggered.connect(self.calibrate_manual)
        # --- View
        mv = mb.addMenu("&View")
        self.act_cross = QAction("Crosshair with mm scale", self, checkable=True)
        self.act_cross.setShortcut(QKeySequence("G"))
        self.act_cross.setChecked(bool(self.settings["crosshair"]))
        self.act_cross.toggled.connect(lambda v: (self._set("crosshair", v), self.view.update()))
        mv.addAction(self.act_cross)
        mv.addSeparator()
        a = mv.addAction("Detect back-lit area automatically")
        a.triggered.connect(self.auto_crop)
        a = mv.addAction("Draw crop area...")
        a.triggered.connect(lambda: self.set_tool("crop"))
        a = mv.addAction("Show full camera image")
        a.triggered.connect(self.no_crop)
        # --- Camera
        mcam = mb.addMenu("C&amera")
        g = QActionGroup(self)
        for i in range(5):
            a = QAction(f"Camera {i}", self, checkable=True)
            a.setChecked(i == int(self.settings["camera"]))
            a.triggered.connect(lambda _=False, k=i: self.change_camera(k))
            g.addAction(a)
            mcam.addAction(a)
        mcam.addSeparator()
        a = mcam.addAction("Camera settings (focus / exposure)...")
        a.triggered.connect(lambda: self.cam and self.cam.open_settings_dialog())
        mr = mcam.addMenu("Resolution")
        g3 = QActionGroup(self)
        cur = tuple(self.settings["resolution"])
        for res in RESOLUTIONS:
            a = QAction(f"{res[0]} x {res[1]}", self, checkable=True)
            a.setChecked(res == cur)
            a.triggered.connect(lambda _=False, r=res: self.set_resolution(r))
            g3.addAction(a)
            mr.addAction(a)
        ma = mcam.addMenu("Frame averaging")
        g2 = QActionGroup(self)
        for n in (1, 4, 8, 16):
            a = QAction(f"{n} frame" + ("s" if n > 1 else ""), self, checkable=True)
            a.setChecked(n == int(self.settings["averaging"]))
            a.triggered.connect(lambda _=False, k=n: self.set_averaging(k))
            g2.addAction(a)
            ma.addAction(a)
        # --- Help
        mh = mb.addMenu("&Help")
        a = mh.addAction("How to measure")
        a.triggered.connect(self.show_help)
        a = mh.addAction("About")
        a.triggered.connect(lambda: QMessageBox.about(
            self, APP_NAME, f"<b>{APP_NAME}</b> {APP_VERSION}<br>Digital profile projector."))

    def _build_status(self):
        sb = self.statusBar()
        self.lbl_msg = QLabel()
        self.lbl_cursor = QLabel()
        self.lbl_scale = QLabel()
        self.lbl_fps = QLabel()
        sb.addWidget(self.lbl_msg, 1)
        sb.addPermanentWidget(self.lbl_cursor)
        sb.addPermanentWidget(self.lbl_scale)
        sb.addPermanentWidget(self.lbl_fps)
        self.update_scale_label()

    def _set(self, key, value):
        self.settings[key] = value
        save_settings(self.settings)

    def message(self, text):
        self.lbl_msg.setText(text)

    def _set_profile(self, key, value):
        self.profile[key] = value
        if self.profile_key:
            self.settings.setdefault("profiles", {})[self.profile_key] = self.profile
            save_settings(self.settings)

    def load_profile(self, key):
        """Called when the camera / resolution delivering frames changes."""
        self.profile_key = key
        prof = self.settings["profiles"].get(key)
        if prof is None:
            prof = self.settings["profiles"][key] = new_profile()
            save_settings(self.settings)
        self.profile = prof
        self.ppm = float(prof["px_per_mm"])
        self.auto_crop_pending = prof.get("crop") is None
        self.clear_all()        # geometry from another camera / resolution is not valid
        self.update_scale_label()
        if not prof["calibrated"]:
            self.message("This camera / resolution is not calibrated yet: "
                         "Calibration → Calibrate with millimetre paper.")

    def update_scale_label(self):
        if self.profile["calibrated"]:
            self.lbl_scale.setText(f"  Scale: {self.ppm:.3f} px/mm  ({self.profile['cal_info']})  ")
            self.lbl_scale.setStyleSheet("")
        else:
            self.lbl_scale.setText(f"  Scale: {self.ppm:.3f} px/mm  – NOT CALIBRATED  ")
            self.lbl_scale.setStyleSheet("color:#c00;font-weight:bold;")

    # ================================================================== camera
    def start_camera(self):
        self.stop_camera()
        self.averager.reset()
        cam = CameraThread(int(self.settings["camera"]), tuple(self.settings["resolution"]))
        cam.frame_ready.connect(self.on_frame)
        cam.status.connect(self.message)
        self.cam = cam
        cam.start()

    def stop_camera(self):
        cam, self.cam = self.cam, None
        if cam is None:
            return
        # no more frames or messages from the old camera, even if it is still finishing a read
        cam.frame_ready.disconnect()
        cam.status.disconnect()
        if not cam.stop():
            # a blocked DirectShow read: keep the thread object alive until it really ends,
            # destroying a running QThread would crash the program
            self._retired_cams.append(cam)
            cam.finished.connect(self._reap_cameras)

    def _reap_cameras(self):
        self._retired_cams = [c for c in self._retired_cams if not c.wait(100)]

    def change_camera(self, idx):
        self._set("camera", idx)
        self.start_camera()

    def set_resolution(self, res):
        self._set("resolution", list(res))
        self.start_camera()

    def set_averaging(self, n):
        self._set("averaging", n)
        self.averager.n = n

    def set_frozen(self, v):
        self.frozen = v
        self.message("FROZEN – image is held. Press Space to continue." if v else "")

    def crop_rect(self):
        c = self.profile.get("crop")
        if c and self.frame_shape:
            H, W = self.frame_shape
            x, y, w, h = c
            x, y = max(0, min(x, W - 2)), max(0, min(y, H - 2))
            return (x, y, max(2, min(w, W - x)), max(2, min(h, H - y)))
        if self.frame_shape:
            return (0, 0, self.frame_shape[1], self.frame_shape[0])
        return None

    def on_frame(self):
        cam = self.cam
        if cam is None:
            return
        bgr = cam.take_frame()          # always take it, so the camera keeps signalling new frames
        if bgr is None or self.frozen:
            return
        self.frame_times.append(time.time())
        self.frame_shape = bgr.shape[:2]
        key = f"cam{cam.index}_{bgr.shape[1]}x{bgr.shape[0]}"
        if key != self.profile_key:
            self.averager.reset()
            self.load_profile(key)
        self.averager.add(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        self.gray = self.averager.mean()
        M.new_frame()
        if self.auto_crop_pending and len(self.averager.buf) >= min(4, self.averager.n):
            self.auto_crop_pending = False
            self.auto_crop(quiet=True)
        if self.tool != "crop":
            self.view.set_region(self.crop_rect())
        else:
            self.view.set_region((0, 0, bgr.shape[1], bgr.shape[0]))
        clip = self.crop_rect()
        for m in self.measurements:
            m.update(self.gray, clip)
        self.view.set_frame(bgr)

    # ================================================================== crop
    def auto_crop(self, quiet=False):
        if self.gray is None:
            return
        r = V.detect_lit_area(self.gray)
        if r is None:
            if not quiet:
                QMessageBox.warning(self, APP_NAME, "Back-lit area could not be found. "
                                    "Is the light on? You can draw the area manually.")
            return
        self._set_profile("crop", list(r))
        self.view.set_region(self.crop_rect())
        self.message(f"Image area: {r[2]}x{r[3]} px ({r[2] / self.ppm:.1f} x {r[3] / self.ppm:.1f} mm)")

    def no_crop(self):
        self._set_profile("crop", None)
        self.auto_crop_pending = False
        self.view.set_region(self.crop_rect())

    # ================================================================== calibration
    def apply_scale(self, ppm, info):
        self.ppm = float(ppm)
        self.profile.update(px_per_mm=self.ppm, calibrated=True, cal_info=info)
        self._set_profile("px_per_mm", self.ppm)
        self.update_scale_label()
        self.view.update()
        self.refresh_panel()

    def calibrate_paper(self):
        if self.gray is None:
            return
        x, y, w, h = self.crop_rect()
        ins = 8
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = V.measure_grid(self.gray[y + ins:y + h - ins, x + ins:x + w - ins])
        finally:
            QApplication.restoreOverrideCursor()
        if not res.ok:
            QMessageBox.warning(self, "Calibration",
                                f"{res.error}.\n\nPlace millimetre paper flat over the whole lit area, "
                                "make sure the lines are sharp (focus) and try again.")
            return
        diff = abs(res.pitch1 - res.pitch2) / res.px_per_mm * 100
        a1, a2 = res.axes
        txt = (f"Millimetre grid found.\n\n"
               f"Axis 1: {a1.pitch:.3f} px/mm  (direction {a1.angle % 180:.1f}°, {a1.n_lines} lines)\n"
               f"Axis 2: {a2.pitch:.3f} px/mm  (direction {a2.angle % 180:.1f}°, {a2.n_lines} lines)\n"
               f"Difference between axes: {diff:.2f} %\n\n"
               f"New scale: {res.px_per_mm:.3f} px/mm  (current {self.ppm:.3f})\n")
        if diff > 1.0:
            txt += ("\nWARNING: the two axes differ by more than 1 %. The paper may be stretched "
                    "or not flat, or the camera may be tilted.\n")
        if not res.confirmed:
            txt += ("\nWARNING: no bolder line every 5 or 10 mm was found, so it is not certain that "
                    "the lines found are the 1 mm lines. Check the drawn grid carefully.\n")
        if self.profile["calibrated"]:
            ratio = res.px_per_mm / self.ppm
            if not 0.8 < ratio < 1.25:
                txt += (f"\nWARNING: this is {ratio:.2f} times the current calibration. Unless the lens, "
                        "zoom or distance has changed, the grid was probably misread.\n")
        txt += ("\nThe grid found is drawn over the image in cyan: every cyan line must lie on a "
                "printed 1 mm line.\n\nApply this calibration?")
        self.grid_overlay = (res, (x + ins, y + ins, w - 2 * ins, h - 2 * ins))
        self.view.update()
        try:
            answer = QMessageBox.question(self, "Calibration", txt)
        finally:
            self.grid_overlay = None
            self.view.update()
        if answer == QMessageBox.Yes:
            self.apply_scale(res.px_per_mm,
                             f"mm paper, {datetime.date.today().isoformat()}")

    def calibrate_manual(self):
        v, ok = QInputDialog.getDouble(self, "Scale", "Pixels per millimetre:", self.ppm, 1.0, 1000.0, 4)
        if ok:
            self.apply_scale(v, f"manual, {datetime.date.today().isoformat()}")

    def finish_cal2(self, a, b):
        dpx = math.dist(a, b)
        v, ok = QInputDialog.getDouble(self, "Calibration",
                                       f"Distance between the two points is {dpx:.2f} px.\n"
                                       "Real distance (mm):", 10.0, 0.001, 1000.0, 4)
        if ok and v > 0:
            self.apply_scale(dpx / v, f"2 points {v:g} mm, {datetime.date.today().isoformat()}")

    # ================================================================== tools
    def set_tool(self, key):
        self.tool = key
        self.pending = []
        self.crop_drag = None
        if key in self.tool_actions:
            self.tool_actions[key].setChecked(True)
        else:
            for a in self.tool_actions.values():
                a.setChecked(False)
        self.help_label.setText(TOOL_HELP[key])
        self.view.left_pans = key == "select"
        self.view.setCursor(Qt.OpenHandCursor if key == "select" else Qt.CrossCursor)
        if self.frame_shape:
            if key == "crop":
                self.view.set_region((0, 0, self.frame_shape[1], self.frame_shape[0]))
            else:
                self.view.set_region(self.crop_rect())
        self.view.update()

    def snap_radius(self):
        return 12.0 / self.view.scale()

    def maybe_snap(self, p, mods):
        if not self.act_snap.isChecked() or (mods & Qt.ControlModifier) or self.gray is None:
            return p
        s = V.snap_to_edge(self.gray, p, self.snap_radius(), self.crop_rect())
        return s if s is not None else p

    def on_press(self, p, button, mods):
        if self.tool == "crop":
            if button == Qt.LeftButton:
                self.crop_drag = [p, p]
            return
        if button == Qt.RightButton:
            if self.tool == "points" and len(self.pending) >= 2:
                self.finish_measurement()
            else:
                self.pending = []
            self.view.update()
            return
        if button != Qt.LeftButton or self.tool == "select":
            return
        self._last_click = p            # raw position, before snapping
        if self.tool in ("points", "cal2"):
            p = self.maybe_snap(p, mods)
        self.pending.append(p)
        if self.tool == "cal2" and len(self.pending) == 2:
            a, b = self.pending
            self.pending = []
            self.view.update()
            self.finish_cal2(a, b)
            self.set_tool("select")
            return
        cls = M.TOOLS.get(self.tool)
        if cls and cls.n_clicks and len(self.pending) == cls.n_clicks:
            self.finish_measurement()
        self.view.update()

    def on_double(self, p, button, mods):
        # a double-click on the last point finishes a Points measurement; any other quick
        # second click is an ordinary click
        if (self.tool == "points" and button == Qt.LeftButton and self.pending
                and self._last_click is not None
                and math.dist(p, self._last_click) * self.view.scale() <= 6):
            if len(self.pending) >= 2:
                self.finish_measurement()
                self.view.update()
            return
        self.on_press(p, button, mods)

    def on_move(self, p):
        if self.crop_drag is not None:
            self.crop_drag[1] = p
        if self.frame_shape:
            c = self.crop_rect()
            ox, oy = c[0] + c[2] / 2, c[1] + c[3] / 2
            self.lbl_cursor.setText(f"  X {(p[0] - ox) / self.ppm:+.3f}  Y {-(p[1] - oy) / self.ppm:+.3f} mm  ")
        self.view.update()

    def on_release(self, p, button):
        if self.tool == "crop" and self.crop_drag is not None and button == Qt.LeftButton:
            (x0, y0), (x1, y1) = self.crop_drag
            self.crop_drag = None
            H, W = self.frame_shape
            x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
            y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
            if x1 - x0 > 20 and y1 - y0 > 20:
                self._set_profile("crop", [int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
                self.auto_crop_pending = False
            self.set_tool("select")

    def finish_measurement(self):
        cls = M.TOOLS[self.tool]
        self.counter += 1
        m = cls(self.pending, self.counter)
        self.pending = []
        if self.gray is not None:
            m.update(self.gray, self.crop_rect())
        self.measurements.append(m)
        self.list.addItem(self._list_item(m))
        self.list.setRowHidden(self.list.count() - 1, not self.is_visible(m))
        self.list.setCurrentRow(self.list.count() - 1 if self.is_visible(m) else -1)
        self.refresh_panel()

    def auto_measure(self):
        if self.gray is None:
            return
        self.set_tool("select")
        # a new run replaces the previous automatic results, manual measurements stay
        self.measurements = [m for m in self.measurements if not m.auto]
        clip = self.crop_rect()
        res = V.auto_measure(self.gray, clip, self.ppm)
        if res.error:
            self.rebuild_list()
            self.message(f"Auto measure: {res.error}")
            return
        new = []
        for pts in res.radii:
            new.append(M.RadiusM(pts, 0, auto=True))
        for pts in res.angles:
            new.append(M.EdgeAngleM(pts, 0, auto=True))
        for pts in res.distances:
            new.append(M.EdgeDistanceM(pts, 0, auto=True))
        for a, b, e0, e1 in res.lines:
            new.append(M.EdgeLineM((a, b), 0, auto=True, ends=(e0, e1)))
        counts = {}
        for m in new:
            m.update(self.gray, clip)
            if not m.ok:
                continue
            self.counter += 1
            m.number = self.counter
            self.measurements.append(m)
            counts[m.kind] = counts.get(m.kind, 0) + 1
        self.rebuild_list()
        if counts:
            plural = {"Radius": "radii", "Angle": "angles", "Distance": "distances", "Edge": "edges"}
            txt = ", ".join(f"{n} {plural[k] if n > 1 else k.lower()}" for k, n in counts.items())
            if res.corners:
                txt += f", {res.corners} sharp corner{'s' if res.corners > 1 else ''}"
            self.message(f"Auto measure: {txt}. Press A again to refresh.")
        else:
            self.message("Auto measure: no edges found in the image area")
        self.view.update()

    def rebuild_list(self):
        self.list.blockSignals(True)
        self.list.clear()
        for i, m in enumerate(self.measurements):
            self.list.addItem(self._list_item(m))
            self.list.setRowHidden(i, not self.is_visible(m))
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self.refresh_panel()

    def delete_selected(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.measurements):
            del self.measurements[i]
            self.list.takeItem(i)
            self.refresh_panel()
            self.view.update()

    def clear_all(self):
        self.measurements.clear()
        self.list.clear()
        self.counter = 0
        self.refresh_panel()
        self.view.update()

    # ---------------------------------------------------------------- visibility / selection
    def is_visible(self, m):
        cb = self.kind_boxes.get(m.kind)
        return cb is None or cb.isChecked()

    def _list_color(self, m):
        return QColor(200, 0, 0) if not m.ok else m.color.darker(150)

    def _list_item(self, m):
        it = QListWidgetItem(m.title(self.ppm))
        it.setForeground(self._list_color(m))
        return it

    def apply_visibility(self):
        self._set("hidden_kinds", [k for k, cb in self.kind_boxes.items() if not cb.isChecked()])
        for i, m in enumerate(self.measurements):
            self.list.setRowHidden(i, not self.is_visible(m))
        i = self.list.currentRow()
        if 0 <= i < len(self.measurements) and not self.is_visible(self.measurements[i]):
            self.list.setCurrentRow(-1)
        self.view.update()

    def on_view_click(self, p):
        """Click without dragging in Pan / Select: select the measurement under the cursor."""
        s = self.view.to_screen(p)
        best, best_d = -1, M.HIT_TOLERANCE
        for i, m in enumerate(self.measurements):
            if self.is_visible(m):
                d = m.hit_distance(s)
                if d <= best_d:
                    best, best_d = i, d
        self.list.setCurrentRow(best)
        if best >= 0:
            self.list.scrollToItem(self.list.item(best))

    def refresh_panel(self):
        for i, m in enumerate(self.measurements):
            t = m.title(self.ppm)
            it = self.list.item(i)
            if it is None:
                continue
            if it.text() != t:
                it.setText(t)
            c = self._list_color(m)
            if it.foreground().color() != c:
                it.setForeground(c)
        i = self.list.currentRow()
        if 0 <= i < len(self.measurements):
            m = self.measurements[i]
            self.details.setText(f"#{m.number} {m.kind}\n\n" + (m.details(self.ppm) if m.ok else m.error))
        else:
            self.details.setText("")
        if len(self.frame_times) > 2:
            dt = self.frame_times[-1] - self.frame_times[0]
            if dt > 0:
                self.lbl_fps.setText(f"  {(len(self.frame_times) - 1) / dt:.0f} fps  ")

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            if self.pending or self.crop_drag:
                self.pending = []
                self.crop_drag = None
                self.view.update()
            elif self.tool == "select" and self.list.currentRow() >= 0:
                self.list.setCurrentRow(-1)
            else:
                self.set_tool("select")
        elif ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self.tool == "points" and len(self.pending) >= 2:
                self.finish_measurement()
                self.view.update()
        elif ev.key() == Qt.Key_Delete:
            self.delete_selected()
        else:
            super().keyPressEvent(ev)

    # ================================================================== drawing
    def draw_overlay(self, p: QPainter):
        view = self.view
        M.begin_labels()
        if self.act_cross.isChecked() and self.tool != "crop" and self.frame_shape:
            self.draw_crosshair(p)
        # the selected measurement is drawn last (on top), the others faded
        sel = self.list.currentRow()
        selm = self.measurements[sel] if 0 <= sel < len(self.measurements) else None
        if selm is not None and not self.is_visible(selm):
            selm = None
        for m in self.measurements:
            if m is not selm and self.is_visible(m):
                m.draw(p, view, self.ppm, M.DIM if selm is not None else M.NORMAL)
        if selm is not None:
            selm.draw(p, view, self.ppm, M.SELECTED)
        # pending clicks
        if self.pending:
            p.setPen(M.pen(M.COL_CLICK, 1.5))
            sp = [view.to_screen(q) for q in self.pending]
            for s in sp:
                M.draw_cross(p, s, 5)
            if self.tool in ("points", "cal2"):
                for i in range(len(sp) - 1):
                    p.drawLine(sp[i], sp[i + 1])
            if self.tool in ("angle", "distance") and len(sp) >= 2:
                p.drawLine(sp[0], sp[1])
            if view.cursor_pos is not None and self.tool in ("points", "cal2", "edge", "angle", "distance"):
                if not (self.tool in ("angle", "distance") and len(sp) == 2):
                    p.setPen(M.pen(M.COL_CLICK, 1, Qt.DashLine))
                    p.drawLine(sp[-1], view.to_screen(view.cursor_pos))
                    d = math.dist(self.pending[-1], view.cursor_pos) / self.ppm
                    if self.tool in ("points", "cal2"):
                        M.draw_label(p, view.to_screen(view.cursor_pos), f"{d:.3f} mm")
        if self.crop_drag is not None:
            (x0, y0), (x1, y1) = self.crop_drag
            p.setPen(M.pen(QColor(255, 220, 0), 2, Qt.DashLine))
            p.drawRect(QRectF(view.to_screen((x0, y0)), view.to_screen((x1, y1))))
        if self.grid_overlay is not None:
            self.draw_grid_overlay(p)
        if self.frozen:
            M.draw_label(p, QPointF(10, 40), "FROZEN", QColor(255, 200, 0), offset=(0, 0))

    def draw_grid_overlay(self, p: QPainter):
        """The lattice found by the mm paper calibration, for checking it against the printed lines."""
        view = self.view
        res, (ox, oy, w, h) = self.grid_overlay
        p.save()
        p.setClipRect(QRectF(view.to_screen((ox - 0.5, oy - 0.5)), view.to_screen((ox + w - 0.5, oy + h - 0.5))))
        p.setPen(M.pen(QColor(0, 230, 255, 200), 1))
        L = math.hypot(w, h)
        for ax in res.axes:
            nx, ny = ax.normal
            for k in range(ax.n_lo, ax.n_hi + 1):
                u = ax.u0 + ax.pitch * k
                bx, by = ox + nx * u, oy + ny * u
                p.drawLine(view.to_screen((bx - ny * L, by + nx * L)), view.to_screen((bx + ny * L, by - nx * L)))
        p.restore()

    def draw_crosshair(self, p: QPainter):
        view = self.view
        x, y, w, h = self.crop_rect()
        cx, cy = x + w / 2, y + h / 2
        col = QColor(255, 210, 0, 150)
        p.setPen(M.pen(col, 1))
        p.drawLine(view.to_screen((x, cy)), view.to_screen((x + w, cy)))
        p.drawLine(view.to_screen((cx, y)), view.to_screen((cx, y + h)))
        step_screen = self.ppm * view.scale()
        if step_screen < 3:
            return
        sc = view.to_screen((cx, cy))
        n_x = int((w / 2) / self.ppm)
        n_y = int((h / 2) / self.ppm)
        for axis, n in ((0, n_x), (1, n_y)):
            for k in range(1, n + 1):
                ln = 8 if k % 5 == 0 else 4
                if k % 5 != 0 and step_screen < 6:
                    continue
                for sgn in (1, -1):
                    off = sgn * k * step_screen
                    if axis == 0:
                        p.drawLine(QPointF(sc.x() + off, sc.y() - ln), QPointF(sc.x() + off, sc.y() + ln))
                    else:
                        p.drawLine(QPointF(sc.x() - ln, sc.y() + off), QPointF(sc.x() + ln, sc.y() + off))

    # ================================================================== misc
    def show_help(self):
        QMessageBox.information(self, "How to measure", (
            "SETUP\n"
            "• View → Detect back-lit area: crops the image to the lit window.\n"
            "• Calibration → Calibrate with millimetre paper: lay mm paper flat over the lit area, "
            "focus, then run. The scale is saved and used next time.\n\n"
            "TOOLS (keys 1-5)\n"
            "1 Points – distances/angles between clicked points (snaps to the edge, Ctrl = free).\n"
            "2 Edge – fits a line to one straight edge: angle to horizontal, straightness.\n"
            "3 Angle – included angle between two straight edges.\n"
            "4 Distance – distance between two (parallel) straight edges.\n"
            "5 Radius – fits a circle to a rounded edge: radius and form deviation.\n"
            "A Auto measure – finds every straight edge, rounded edge and corner of the part and "
            "measures all angles, radii, edge lengths and distances between parallel edges. "
            "Press A again after moving the part; manual measurements are kept.\n\n"
            "Edge tools find the shadow edge to a fraction of a pixel, so you only need to click "
            "near the edge. Values update live while the part is in view.\n\n"
            "VIEW\n"
            "Mouse wheel: zoom   •   Middle button: pan   •   F: fit   •   Space: freeze image\n"
            "Right-click / Esc: cancel current clicks   •   Delete: remove selected measurement\n\n"
            "ACCURACY TIPS\n"
            "• Focus sharply on the edge; set fixed exposure in Camera settings.\n"
            "• Keep the part still – several frames are averaged.\n"
            "• For radius, use as much of the arc as possible, but stay away from the tangent points."))

    def closeEvent(self, ev):
        self.stop_camera()
        for c in self._retired_cams:
            c.wait(3000)
        save_settings(self.settings)
        super().closeEvent(ev)


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("OpticalCompass.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
