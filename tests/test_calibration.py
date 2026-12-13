"""Millimetre paper calibration: right scale, or a refusal / warning - never a confident wrong scale."""
import pytest

import synthetic as S
import vision as V


@pytest.mark.parametrize("ppm, angle", [(10, 3.7), (14, 0.0), (14, 31.0), (25.8, 3.7), (25.8, -12.0),
                                        (50, 31.0), (80, 3.7)])
def test_scale_is_found(ppm, angle):
    r = V.measure_grid(S.mm_paper(ppm, angle))
    assert r.ok, r.error
    assert r.px_per_mm == pytest.approx(ppm, rel=0.003)


def test_faint_1mm_lines_are_still_found():
    r = V.measure_grid(S.mm_paper(25.8, 3.7, thin_contrast=0.12))
    assert r.ok, r.error
    assert r.px_per_mm == pytest.approx(25.8, rel=0.003)
    assert r.confirmed                 # bold lines every 5 / 10 mm seen on both axes


@pytest.mark.parametrize("ppm, angle, thin, medium", [(4, 3.7, 0.12, True), (6, 31.0, 0.12, True),
                                                      (6, 3.7, 0.12, False), (8, -12.0, 0.12, False)])
def test_never_confidently_wrong_at_low_magnification(ppm, angle, thin, medium):
    # the 1 mm lines are (almost) invisible here: the result may be refused or unconfirmed, but a
    # confirmed result must be right
    r = V.measure_grid(S.mm_paper(ppm, angle, thin_contrast=thin, medium=medium))
    if r.ok and r.confirmed:
        assert r.px_per_mm == pytest.approx(ppm, rel=0.003)


def test_blank_image_is_refused():
    import numpy as np
    r = V.measure_grid(np.full((500, 700), 180, np.float32))
    assert not r.ok
