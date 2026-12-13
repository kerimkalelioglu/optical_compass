# Optical Compass

A digital profile projector for Windows. It checks ground carbide cutters and other small parts
against a back light with an ordinary USB camera.

The part's shadow is captured by the camera, edges are located to a fraction of a pixel, and
lengths, angles, distances and radii are measured in millimetres – live, while the part is in view.

One press of **A** (Auto measure) on a real cutter, shown one measurement type at a time:

| Edges | Angles |
|---|---|
| [![Edge lengths](docs/images/edges.jpg)](docs/images/edges.jpg) | [![Angles](docs/images/angles.jpg)](docs/images/angles.jpg) |
| **Radii** | **Distances** |
| [![Radii](docs/images/radii.jpg)](docs/images/radii.jpg) | [![Distances between parallel edges](docs/images/distances.jpg)](docs/images/distances.jpg) |

> **TODO:** photo of the setup

## Features

- **Manual tools**: point-to-point distances and angles, straight edge (angle, straightness),
  included angle between two edges, distance between parallel edges, radius / diameter with form
  deviation
- **Auto measure**: finds every straight edge, rounded edge and corner of the silhouette and
  measures all angles, radii, edge lengths and distances between parallel edges in one key press
- **Sub-pixel edge detection** with robust line and circle fitting (outliers such as dust are rejected)
- **Calibration** with ordinary millimetre paper (automatic, FFT based), with two points a known
  distance apart, or by entering the scale manually
- Calibration and crop area are stored **per camera and resolution**
- Frame averaging to reduce sensor noise, freeze frame, crosshair with millimetre scale, zoom and pan

## Hardware

The software needs a back-lit setup: the part sits between a uniform light source and the camera,
so it appears as a dark silhouette on a bright background.

> **TODO:** bill of materials (camera, lens, back light, mechanical parts), assembly notes, photos

Mechanical drawings and STEP files are in [`hardware/`](hardware/).

## Installation

Download the installer from the [Releases](../../releases) page and run it (Windows 10/11, 64-bit).

### Running from source

Requires Python 3.12 (`winget install Python.Python.3.12`).

```bat
run_dev.bat
```

The first run creates a virtual environment in `%LOCALAPPDATA%\OpticalCompassDev\venv` and installs
the packages from `requirements.txt`.

### Running the tests

```bat
run_tests.bat
```

The tests need no camera: they use synthetic images with known geometry and a simulated camera.

### Building the installer

Requires [Inno Setup 6](https://jrsoftware.org/isinfo.php) in addition.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

The installer is written to `release\`.

## Usage

1. **Crop**: *View → Detect back-lit area automatically* limits the image to the lit window
   (done automatically for a new camera).
2. **Calibrate**: lay millimetre paper flat over the lit area, focus, then
   *Calibration → Calibrate with millimetre paper*. Check that the proposed scale is plausible
   before accepting it.
3. **Measure**: choose a tool or press **A** for auto measure.

Every measurement type has its own colour – edges blue, angles orange, radii purple, distances green,
points pink – in the image and in the list. Labels show what they are: `L` length, `∠` angle,
`R` radius, `↔` distance. Use the *Show* check boxes above the list to hide types you do not need,
and click a measurement in the image or in the list to highlight it (the others fade; Esc deselects).

| Key | Action |
|---|---|
| 1 – 5 | Points, Edge, Angle, Distance, Radius tool |
| A | Auto measure (replaces previous automatic results, manual ones stay) |
| Space | Freeze / unfreeze the image |
| F | Fit image to window |
| G | Crosshair with mm scale |
| Esc | Cancel current clicks / back to Pan |
| Delete | Remove the selected measurement |
| Mouse wheel / middle button | Zoom / pan |
| Ctrl + click | Place a point without snapping to the edge |

Tips for accuracy:

- Focus sharply on the edge and set a fixed exposure in *Camera → Camera settings*.
- Keep the part still – several frames are averaged.
- For a radius, use as much of the arc as possible but stay away from the tangent points.

## Accuracy

> **TODO:** measured repeatability and accuracy with reference gauges, magnification used

The program does not correct lens distortion. Calibrate with the same camera, lens, focus and
resolution you measure with, and verify against a known reference before relying on results.

## Project status and support

I built this for my own workshop and share it as it is, in the hope that it is useful to others.
**There is no support or warranty of any kind.** Issues and pull requests are welcome, but I may
not be able to answer or merge them. Always verify measurements that matter against a calibrated
instrument.

## License

Copyright (C) 2026 kerimkalelioglu

- Software (everything outside `hardware/`): [GNU GPL v3.0](LICENSE)
- Hardware designs in `hardware/`: [CERN-OHL-S v2](hardware/LICENSE)

Both are reciprocal licences: you may use, modify and sell this work, but if you distribute a
modified version you must publish its source / design files under the same licence.
