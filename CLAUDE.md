# Optical Compass

Digital profile projector for checking ground carbide cutters (Windows desktop app). The part's
shadow (dark silhouette on a bright back light) is captured with a USB camera; edges are found to
sub-pixel precision and lengths, angles, distances and radii are measured in mm.

Everything in the repository – code, UI text, comments, docs, commit messages, release notes – is in
English. Open source: software GPL-3.0 (`LICENSE`), hardware designs in `hardware/` CERN-OHL-S-2.0.
Public repo: https://github.com/kerimkalelioglu/optical_compass (no support/warranty promised).

## Run / build

- Development: `run_dev.bat` → creates the venv with `setup_dev.ps1` if missing, then runs `app\main.py`.
- Tests: `run_tests.bat` (see Tests below).
- venv and build folders live **outside the project folder** in `%LOCALAPPDATA%\OpticalCompassDev\`
  (the project sits in a synced cloud folder); `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out too.
  Keep it that way.
- Python 3.12 required (`py -3.12`). Pinned dependencies in `requirements.txt`.
  `opencv-python-headless` is deliberate (avoids a Qt clash with PySide6).
- Installer: `build.ps1` → PyInstaller (`--windowed`) + Inno Setup (`installer.iss`, expected at
  `%LOCALAPPDATA%\Programs\Inno Setup 6`, i.e. `winget install JRSoftware.InnoSetup --scope user`) →
  `release\OpticalCompass-Setup-<version>.exe`. Version is read from `APP_VERSION` in `app/main.py`.

## Release process

1. Bump `APP_VERSION` in `app/main.py` (semver; bug fixes and small features → patch).
2. `run_tests.bat` must pass; `build.ps1`, then smoke-test the packaged exe
   (`%LOCALAPPDATA%\OpticalCompassDev\build\dist\OpticalCompass\OpticalCompass.exe` starts and keeps running).
3. Commit, `git push`, then `gh release create vX.Y.Z release\OpticalCompass-Setup-X.Y.Z.exe` with short
   English notes: what changed for the user, "installs over earlier versions, settings and calibration
   are kept", "provided as is, without support or warranty".
- `release/` is git-ignored; installers only go to GitHub Releases.
- Commits use the GitHub noreply address (repo-local git config), never a personal e-mail.
- `.git` is synced by the cloud folder: never run git on two machines at once.
- In a fresh shell `gh` may need the PATH reloaded from the registry after its winget install.

Released: 1.0.0 (first public), 1.0.1 (frame queue, camera hand-over, calibration, quick clicks),
1.0.2 (colours / show-hide / click-to-select, per-frame performance), 1.0.3 (settings robustness).
On `main` since 1.0.3, not released (no change to the program): automated test set, docs.

## Layout

| File | Role |
|---|---|
| `app/main.py` | `MainWindow`: toolbar/menus, settings load/validate/save, calibration dialogs + grid overlay, crop, tool state machine, measurement list with show/hide and selection, overlay drawing, `FrameAverager` |
| `app/camera.py` | `CameraThread` (QThread, DirectShow): capture, newest-frame hand-off, reconnect after unplug, camera settings dialog |
| `app/viewer.py` | `ImageView`: aspect-preserving display, zoom around cursor, pan, click/double-click signals, screen↔image transform |
| `app/vision.py` | Pure image processing (no Qt): sub-pixel edges, line/circle fits, auto profile analysis, lit-area detection, mm-paper line-lattice calibration |
| `app/measure.py` | Measurement classes (`PolylineM`, `EdgeLineM`, `EdgeAngleM`, `EdgeDistanceM`, `RadiusM`), per-frame line-fit cache, colours, labels, hit testing |
| `app/make_icon.py` | Generates `icon.ico` (run by the build) |
| `tests/` | pytest test set (see Tests) |
| `hardware/` | STEP files / drawings of the setup (still to be added) |
| `run_dev.bat`, `run_tests.bat`, `setup_dev.ps1`, `build.ps1`, `installer.iss` | Run, test, dev environment, installer build |
| `requirements.txt` / `requirements-dev.txt` | Program dependencies (bundled) / + pytest for development |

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

## Design decisions

- **Frames are dropped, never queued**: `CameraThread` keeps only the newest frame (`take_frame()`);
  `frame_ready` carries no data and is emitted only after the previous frame was taken.
- **Camera hand-over**: `MainWindow.stop_camera()` disconnects the old thread; if it does not stop within
  3 s (hung DirectShow read) it is kept in `_retired_cams` until `finished`, so it is never destroyed
  while running. A new thread retries opening the device for 5 s.
- **mm-paper calibration** (`measure_grid`): FFT only for the grid directions; the image is projected
  onto each direction, every printed line is located, and the coarsest regular lattice that explains
  ~all lines is the 1 mm pitch. Bolder lines every 5/10 mm confirm it (`GridAxis.major`); a bold line
  every 2nd line means only 5 mm lines were found → refused; axes differing > 3 % → refused. The dialog
  draws the lattice over the image and warns if the scale differs from the current calibration by > ~25 %.
  Do not go back to picking the strongest FFT peak: it locks onto harmonics or the 5/10 mm period.
- **Quick clicks**: Qt delivers a quick second press as a double-click; `ImageView` forwards it as
  `mouse_double(p, button, mods)` and `MainWindow.on_double` treats it as a normal click, except a
  double-click on the last Points point, which finishes the measurement.
- **Per-frame cost**: edge line fits are cached per image in `measure.py` (`fit_line`, cleared by
  `new_frame()` from `on_frame`), so edge/angle/distance measurements on the same edge share one fit.
  `fit_edge_arc` only extracts edge points from the bounding box of the clicked arc. Auto measure pairs
  every edge only with the nearest parallel edge on each side.
- **Measurement display**: one colour per type (edge blue, angle orange, radius purple, distance green,
  points pink; `M.KINDS`); labels prefixed `L` / `∠` / `R` / `↔`, always with units.
  `Measurement.draw(p, view, ppm, state)` with `NORMAL` / `SELECTED` (thicker, lighter, dark halo, drawn
  last) / `DIM` (others while one is selected, `DIM_ALPHA`). Drawing records screen geometry
  (`_hit_segs`, `_hit_rects`) for `hit_distance()`, used by click-to-select (`ImageView.clicked` = left
  click without drag in Pan mode). Hidden types (`settings["hidden_kinds"]`) are neither drawn nor listed.
- **Settings robustness**: `load_settings` validates every field (`_clean_settings` / `_clean_profile`),
  an unreadable file is kept as `settings.json.damaged`, and `save_settings` writes a temp file and swaps
  it in, so a crash while saving cannot corrupt it.

## Tests

`run_tests.bat` (or `python -m pytest tests -p no:cacheprovider` in the dev venv) runs 41 tests in ~45 s,
no camera needed. Run it before every release. pytest is in `requirements-dev.txt` (installed by
`setup_dev.ps1`), not in the build requirements.
- `tests/conftest.py`: headless Qt (`QT_QPA_PLATFORM=offscreen`), private `APPDATA` temp folder so the
  real settings are never touched.
- `tests/synthetic.py`: images with known geometry – exact sub-pixel edges, parallel band, tilted edge,
  disk, a stepped part, a comb, millimetre paper.
- `test_vision.py` (sub-pixel accuracy, auto measure), `test_calibration.py` (right scale or refusal,
  never a confident wrong scale), `test_settings.py` (damaged files), `test_app.py` (real window with a
  fake camera: frame dropping, hung-camera hand-over, quick clicks, click-to-select, calibration dialog).
- Every bug fix or feature gets a test here. Reproduce a bug in a test first; the tests were checked to
  fail when the 1.0.1 frame-queue and quick-click bugs are put back.
- `test_app.py` patches `camera.CameraThread._open` with a fake capture (`FakeCap.hang` simulates a stuck
  read) or replaces `MainWindow.start_camera` and shows a fixed image (`still_window.show_image`).
  Click tests send `QMouseEvent`s to the view; a quick second click must be sent as `MouseButtonDblClick`.
- Real hardware reference: camera 1 at 1920×1080, lit area ~968×643 px, calibrates to ~25.8 px/mm
  (field ~38 × 25 mm).

## Next steps

- README TODOs: screenshot, photos of the setup, bill of materials, accuracy measured against a known
  gauge; STEP files / drawings into `hardware/`.

## Known limitations

- Calibration uses one scale for both axes (mean of the two grid axes; the dialog warns above 1 %
  difference) and does not correct lens distortion.
