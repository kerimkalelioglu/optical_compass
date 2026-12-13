"""Edge, line, circle and auto-measure accuracy on images with known geometry."""
import math

import numpy as np
import pytest

import measure as M
import synthetic as S
import vision as V


@pytest.mark.parametrize("x_edge", [300.0, 300.37, 300.5, 300.81])
def test_straight_edge_is_found_to_sub_pixel(x_edge):
    g = S.vertical_edge(x_edge)
    lf = V.fit_edge_line(g, (x_edge + 1, 100), (x_edge + 1, 300), 8)
    assert lf.ok
    assert lf.c[0] == pytest.approx(x_edge, abs=0.03)


@pytest.mark.parametrize("angle", [0.0, 12.5, 37.0, 90.0, 141.3])
def test_edge_direction(angle):
    g = S.tilted_edge(angle)
    a = math.radians(angle)
    c = np.array([250.0, 200.0])
    d = np.array([math.cos(a), math.sin(a)])
    lf = V.fit_edge_line(g, c - 80 * d, c + 80 * d, 8)
    assert lf.ok
    found = math.degrees(math.atan2(lf.d[1], lf.d[0])) % 180
    assert abs((found - angle % 180 + 90) % 180 - 90) < 0.05


def test_distance_between_parallel_edges():
    g = S.band(300.2, 520.9)
    m = M.EdgeDistanceM([(100, 300), (500, 300), (100, 521), (500, 521)], 1)
    m.update(g, None)
    assert m.ok
    assert m.dist == pytest.approx(220.7, abs=0.05)
    assert m.par < 0.05


def test_radius():
    cx, cy, r = 400.4, 300.7, 61.3
    g = S.disk(cx, cy, r)
    pts = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in (0.3, 1.0, 1.7)]
    cf = V.fit_edge_arc(g, *pts, 8)
    assert cf.ok
    assert cf.r == pytest.approx(r, abs=0.1)
    assert np.hypot(*(cf.center - [cx, cy])) < 0.1


def test_radius_clicked_on_a_straight_edge_is_refused():
    g = S.vertical_edge(300.4)
    cf = V.fit_edge_arc(g, (300, 100), (300.6, 200), (300, 300), 8)
    assert not cf.ok


def _auto(g, clip, ppm=25.7):
    res = V.auto_measure(g, clip, ppm)
    ms = ([M.RadiusM(p, 0, auto=True) for p in res.radii] + [M.EdgeAngleM(p, 0, auto=True) for p in res.angles]
          + [M.EdgeDistanceM(p, 0, auto=True) for p in res.distances]
          + [M.EdgeLineM((a, b), 0, auto=True, ends=(e0, e1)) for a, b, e0, e1 in res.lines])
    M.new_frame()
    for m in ms:
        m.update(g, clip)
    return res, [m for m in ms if m.ok]


def test_auto_measure_finds_every_feature_of_a_part():
    g = S.part()
    res, ms = _auto(g, S.PART_CLIP)
    kinds = {m.kind for m in ms}
    assert kinds == {"Edge", "Angle", "Radius", "Distance"}
    # tip: included angle 2 * atan(240 / 250)
    tip = math.degrees(2 * math.atan(240 / 250))
    assert any(abs(m.ang - tip) < 0.1 for m in ms if m.kind == "Angle")
    radii = sorted(m.cf.r for m in ms if m.kind == "Radius")
    assert any(abs(r - 40) < 1.5 for r in radii) and any(abs(r - 60) < 1.5 for r in radii)
    # shaft diameter (y 400..680)
    assert any(abs(m.dist - 280) < 1.0 for m in ms if m.kind == "Distance")


def test_auto_distances_pair_only_neighbouring_edges():
    g = S.comb()
    res, ms = _auto(g, S.PART_CLIP)
    dists = [m.dist for m in ms if m.kind == "Distance"]
    # all-pairs gave 77 here; each edge is paired with at most one edge per side
    assert len(res.distances) <= len(res.lines)
    assert sum(abs(d - 120) < 1.0 for d in dists) >= 6        # tooth widths


def test_line_fits_are_shared_within_a_frame():
    g = S.band(300.2, 520.9)
    M.new_frame()
    e = M.EdgeLineM([(100, 300), (500, 300)], 1)
    d = M.EdgeDistanceM([(100, 300), (500, 300), (100, 521), (500, 521)], 2)
    e.update(g, None)
    d.update(g, None)
    assert d.l1 is e.lf
    M.new_frame()
    e.update(g, None)
    assert d.l1 is not e.lf
