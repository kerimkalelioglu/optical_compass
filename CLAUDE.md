# Optical Compass

Digital profile projector for checking ground carbide cutters (Windows desktop app). The part's
shadow (dark silhouette on a bright back light) is captured with a USB camera; edges are found to
sub-pixel precision and lengths, angles, distances and radii are measured in mm.

Everything in the repository – code, UI text, comments, docs – is in English.
Open source: software GPL-3.0 (`LICENSE`), hardware designs in `hardware/` CERN-OHL-S-2.0.

## Run / build

- Development: `run_dev.bat` → creates the venv with `setup_dev.ps1` if missing, then runs `app\main.py`.
- venv and build folders live **outside the project folder** in `%LOCALAPPDATA%\OpticalCompassDev\`
  (the project sits in a synced cloud folder); `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out too.
  Keep it that way.
- Python 3.12 required (`py -3.12`). Pinned dependencies in `requirements.txt`.
  `opencv-python-headless` is deliberate (avoids a Qt clash with PySide6).
- Release: `build.ps1` → PyInstaller (`--windowed`) + Inno Setup (`installer.iss`) →
  `release\OpticalCompass-Setup-<version>.exe`. Version is read from `APP_VERSION` in `app/main.py`.
  `release/` is git-ignored; installers go to GitHub Releases.
- No test suite; verification is done by running the app with a camera.

## Layout

| File | Role |
|---|---|
| `app/main.py` | `MainWindow`: toolbar/menus, settings, calibration, crop, tool state machine, overlay drawing, `FrameAverager` |
| `app/camera.py` | `CameraThread` (QThread, DirectShow): capture, reconnect after unplug, camera settings dialog |
| `app/viewer.py` | `ImageView`: aspect-preserving display, zoom around cursor, pan, screen↔image transform |
| `app/vision.py` | Pure image processing (no Qt): sub-pixel edges, line/circle fits, auto profile analysis, lit-area detection, mm-paper FFT calibration |
| `app/measure.py` | Measurement classes (`PolylineM`, `EdgeLineM`, `EdgeAngleM`, `EdgeDistanceM`, `RadiusM`) + label drawing |
| `app/make_icon.py` | Generates `icon.ico` (run by the build) |
| `hardware/` | STEP files / drawings of the setup |

## Key concepts / rules

- **Coordinates**: all geometry is kept in full-frame pixel coordinates `(x, y)` float64; converted to mm
  only for display via `ppm` (px/mm). Pixel centres are on integer coordinates (pixel i = [i-0.5, i+0.5)).
- **Edge detection**: iso-contour at the local mid grey level (midpoint of 5th/95th percentile in the
  box); below `MIN_CONTRAST` there is "no edge". Line/circle fits reject outliers with a MAD criterion.
- **Live measurements**: measurements store the clicked points and are re-fitted on every frame in
  `on_frame` via `update()` (on the averaged grey image). Freeze (Space) holds the frame.
- **Profiles**: calibration (`px_per_mm`) and crop are stored per camera + **actually delivered**
  resolution, key `cam{idx}_{W}x{H}`. Changing profile clears all measurements.
- **Settings**: `%APPDATA%\OpticalCompass\settings.json`. `load_settings` migrates the old 1.0 format.
- **Auto measure (A)**: replaces previous automatic measurements, manual ones stay. Automatic
  measurements use a narrow search band (`AUTO_BAND_HALF_WIDTH`).
- `vision.py` must stay independent of Qt.

## Open issues (from the 2026-12-13 code review, not fixed yet)

1. **Unbounded frame queue**: `CameraThread.frame_ready` is a queued signal; if `on_frame` is slower than
   the camera, frames pile up (lag + memory). Fix: keep only the latest frame, drop older ones.
2. **Possible crash on camera change**: `stop()` gives up after 3 s; a parent-less QThread can be garbage
   collected while running. Old thread's signals stay connected. Fix: disconnect + keep reference /
   `deleteLater`.
3. **mm-paper calibration can lock onto the wrong period** (`measure_grid`): a harmonic of the 10 mm bold
   lines coincides with a 2 mm period (2× error); at low magnification the 5 mm period enters the search
   band (5× error). The axis-difference warning does not catch this.
4. **Fast second click is swallowed**: because of the `ImageView.mouseDoubleClickEvent` override, a quick
   second click adds no point in tools other than Points.
5. `fit_edge_arc` can grow its search box to the whole crop for large radii (slow on every frame).
6. Auto parallel-edge distances are O(n²) and all are re-fitted every frame.
7. Minor: `load_settings` shallow copy mutates `DEFAULTS["profiles"]`; `KeyError` on a corrupt profile;
   auto edge label lacks "mm"; calibration averages both axes / no lens distortion correction.
