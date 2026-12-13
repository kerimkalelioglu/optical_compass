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

## Design decisions (1.0.1)

- **Frames are dropped, never queued**: `CameraThread` keeps only the newest frame (`take_frame()`);
  `frame_ready` carries no data and is emitted only after the previous frame was taken.
- **Camera hand-over**: `MainWindow.stop_camera()` disconnects the old thread; if it does not stop within
  3 s (hung DirectShow read) it is kept in `_retired_cams` until `finished`, so it is never destroyed
  while running. A new thread retries opening the device for 5 s.
- **mm-paper calibration** (`measure_grid`): FFT only for the grid directions; the image is projected
  onto each direction, every printed line is located, and the coarsest regular lattice that explains
  ~all lines is the 1 mm pitch. Bolder lines every 5/10 mm confirm it (`GridAxis.major`); a bold line
  every 2nd line means only 5 mm lines were found → refused. The dialog draws the lattice over the image
  and warns if the scale differs from the current calibration by more than ~25 %.
- **Quick clicks**: Qt delivers a quick second press as a double-click; `ImageView` forwards it as
  `mouse_double(p, button, mods)` and `MainWindow.on_double` treats it as a normal click, except a
  double-click on the last Points point, which finishes the measurement.

- **Per-frame cost**: edge line fits are cached per image in `measure.py` (`fit_line`, cleared by
  `new_frame()` from `on_frame`), so edge/angle/distance measurements on the same edge share one fit.
  `fit_edge_arc` only extracts edge points from the bounding box of the clicked arc. Auto measure pairs
  every edge only with the nearest parallel edge on each side.

- **Measurement display**: each class has a `color`; `Measurement.draw(p, view, ppm, state)` with state
  `NORMAL` / `SELECTED` (thicker, lighter, dark halo, drawn last) / `DIM` (others while one is selected).
  Drawing records screen geometry (`_hit_segs`, `_hit_rects`) used by `hit_distance()` for click-to-select
  (`ImageView.clicked` = left click without drag in Pan mode). Hidden types (`settings["hidden_kinds"]`)
  are neither drawn nor listed.

- **Settings robustness**: `load_settings` validates every field (`_clean_settings` / `_clean_profile`),
  an unreadable file is kept as `settings.json.damaged`, and `save_settings` writes a temp file and swaps
  it in, so a crash while saving cannot corrupt it.

## Known limitations

- Calibration uses one scale for both axes (mean of the two grid axes; the dialog warns above 1 %
  difference) and does not correct lens distortion.
