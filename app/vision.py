"""Image processing for the optical profile projector.

All coordinates are full-frame pixel coordinates (x, y) as float64.
The silhouette is dark on a bright (back-lit) background.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_CONTRAST = 25.0      # grey levels between object and background required for an edge
EDGE_BLUR_SIGMA = 0.7    # light smoothing before sub-pixel edge extraction
MIN_ARC_DEG = 15.0       # shorter arcs give an unreliable radius


# ---------------------------------------------------------------------------
# Sub-pixel edge points
# ---------------------------------------------------------------------------
def _crossings(g: np.ndarray) -> np.ndarray:
    """Sub-pixel zero crossings of g between 4-neighbours. Returns Nx2 (x, y)."""
    out = []
    a, b = g[:, :-1], g[:, 1:]
    m = ((a < 0) != (b < 0)) & (a != b)
    ys, xs = np.nonzero(m)
    if len(xs):
        av, bv = a[m], b[m]
        out.append(np.column_stack([xs + av / (av - bv), ys]))
    a, b = g[:-1, :], g[1:, :]
    m = ((a < 0) != (b < 0)) & (a != b)
    ys, xs = np.nonzero(m)
    if len(xs):
        av, bv = a[m], b[m]
        out.append(np.column_stack([xs, ys + av / (av - bv)]))
    if not out:
        return np.empty((0, 2))
    return np.vstack(out).astype(np.float64)


def edge_points_in_box(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                       clip: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, str]:
    """Sub-pixel edge points (iso-contour at the local mid grey level) inside a box.

    gray: float32 full frame. clip: (x, y, w, h) region edges are restricted to.
    Returns (points Nx2, error message or "").
    """
    H, W = gray.shape
    cx0, cy0, cx1, cy1 = 0, 0, W, H
    if clip is not None:
        cx0, cy0 = clip[0], clip[1]
        cx1, cy1 = clip[0] + clip[2], clip[1] + clip[3]
    bx0 = max(int(math.floor(min(x0, x1))) - 2, cx0)
    by0 = max(int(math.floor(min(y0, y1))) - 2, cy0)
    bx1 = min(int(math.ceil(max(x0, x1))) + 3, cx1)
    by1 = min(int(math.ceil(max(y0, y1))) + 3, cy1)
    if bx1 - bx0 < 3 or by1 - by0 < 3:
        return np.empty((0, 2)), "Region is outside the image area"
    # blur with a margin so the box border is not affected
    mx0, my0 = max(bx0 - 4, 0), max(by0 - 4, 0)
    mx1, my1 = min(bx1 + 4, W), min(by1 + 4, H)
    sub = cv2.GaussianBlur(gray[my0:my1, mx0:mx1], (0, 0), EDGE_BLUR_SIGMA)
    sub = sub[by0 - my0:by1 - my0, bx0 - mx0:bx1 - mx0]
    lo, hi = np.percentile(sub, [5, 95])
    if hi - lo < MIN_CONTRAST:
        return np.empty((0, 2)), "No edge found here (low contrast)"
    level = 0.5 * (lo + hi)
    pts = _crossings(sub - level)
    pts[:, 0] += bx0
    pts[:, 1] += by0
    return pts, ""


def snap_to_edge(gray, p, radius, clip=None):
    """Nearest sub-pixel edge point to p within radius, or None."""
    pts, _ = edge_points_in_box(gray, p[0] - radius, p[1] - radius, p[0] + radius, p[1] + radius, clip)
    if len(pts) == 0:
        return None
    d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
    i = int(np.argmin(d))
    if d[i] > radius:
        return None
    return (float(pts[i, 0]), float(pts[i, 1]))


# ---------------------------------------------------------------------------
# Line fit
# ---------------------------------------------------------------------------
@dataclass
class LineFit:
    ok: bool
    error: str = ""
    c: np.ndarray = field(default_factory=lambda: np.zeros(2))   # point on line (centroid)
    d: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))  # unit direction
    t0: float = 0.0          # extent along d (relative to c)
    t1: float = 0.0
    rms: float = 0.0         # px
    pkpk: float = 0.0        # straightness, px
    n: int = 0

    def p0(self):
        return self.c + self.d * self.t0

    def p1(self):
        return self.c + self.d * self.t1

    @property
    def normal(self):
        return np.array([-self.d[1], self.d[0]])


def fit_edge_line(gray, a, b, halfw, clip=None) -> LineFit:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    if L < 3:
        return LineFit(False, "Points are too close")
    d = (b - a) / L
    nrm = np.array([-d[1], d[0]])
    corners = [a + nrm * halfw, a - nrm * halfw, b + nrm * halfw, b - nrm * halfw]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    pts, err = edge_points_in_box(gray, min(xs), min(ys), max(xs), max(ys), clip)
    if err:
        return LineFit(False, err)
    rel = pts - a
    t = rel @ d
    s = rel @ nrm
    pts = pts[(t >= 0) & (t <= L) & (np.abs(s) <= halfw)]
    if len(pts) < 6:
        return LineFit(False, "No edge found along the selection")
    keep = np.ones(len(pts), bool)
    for _ in range(4):
        q = pts[keep]
        if len(q) < 6:
            return LineFit(False, "Edge is not straight here")
        c = q.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((q - c).T))
        dd = v[:, 1]
        nn = np.array([-dd[1], dd[0]])
        res = (pts - c) @ nn
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new_keep = np.abs(res) <= max(3.0 * mad, 0.35)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    q = pts[keep]
    c = q.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((q - c).T))
    dd = v[:, 1]
    if dd @ d < 0:
        dd = -dd
    nn = np.array([-dd[1], dd[0]])
    res = (q - c) @ nn
    tt = (q - c) @ dd
    return LineFit(True, "", c, dd, float(tt.min()), float(tt.max()),
                   float(np.sqrt(np.mean(res ** 2))), float(res.max() - res.min()), len(q))


def line_intersection(l1: LineFit, l2: LineFit):
    """Intersection point of two infinite lines or None if parallel."""
    den = l1.d[0] * l2.d[1] - l1.d[1] * l2.d[0]
    if abs(den) < 1e-9:
        return None
    r = l2.c - l1.c
    t = (r[0] * l2.d[1] - r[1] * l2.d[0]) / den
    return l1.c + l1.d * t


def wedge_angle(l1: LineFit, l2: LineFit, mid1, mid2):
    """Included angle (deg) between the two edge rays that start at the intersection
    and point toward the selected portions of each edge. Returns (angle, vertex, r1, r2)."""
    x = line_intersection(l1, l2)
    if x is None:
        return 0.0, None, l1.d, l2.d
    r1 = l1.d if (np.asarray(mid1) - x) @ l1.d >= 0 else -l1.d
    r2 = l2.d if (np.asarray(mid2) - x) @ l2.d >= 0 else -l2.d
    ang = math.degrees(math.acos(float(np.clip(r1 @ r2, -1.0, 1.0))))
    return ang, x, r1, r2


def line_angle_deg(l1: LineFit, l2: LineFit) -> float:
    """Acute angle between two lines (deg), 0 = parallel."""
    c = abs(float(np.clip(l1.d @ l2.d, -1.0, 1.0)))
    return math.degrees(math.acos(c))


# ---------------------------------------------------------------------------
# Circle / arc fit
# ---------------------------------------------------------------------------
def circle_from_3(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return np.array([ux, uy]), math.hypot(ax - ux, ay - uy)


def fit_circle(pts):
    """Least-squares (geometric) circle fit. Returns (center, r)."""
    m = pts.mean(axis=0)
    u = pts - m
    A = np.column_stack([u[:, 0], u[:, 1], np.ones(len(u))])
    bb = (u ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, bb, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-12))
    for _ in range(50):  # Gauss-Newton on geometric distances
        dx = u[:, 0] - cx
        dy = u[:, 1] - cy
        dist = np.hypot(dx, dy)
        dist[dist < 1e-12] = 1e-12
        J = np.column_stack([-dx / dist, -dy / dist, -np.ones(len(u))])
        res = dist - r
        delta, *_ = np.linalg.lstsq(J, -res, rcond=None)
        cx, cy, r = cx + delta[0], cy + delta[1], r + delta[2]
        if np.abs(delta).max() < 1e-7:
            break
    return np.array([cx, cy]) + m, abs(r)


def _arc_span(center, p1, p2, p3):
    """Start angle and ccw span (rad) of the arc p1 -> p2 -> p3."""
    a1, a2, a3 = (math.atan2(p[1] - center[1], p[0] - center[0]) for p in (p1, p2, p3))
    tau = 2 * math.pi
    if (a2 - a1) % tau < (a3 - a1) % tau:
        return a1, (a3 - a1) % tau
    return a3, (a1 - a3) % tau


@dataclass
class CircleFit:
    ok: bool
    error: str = ""
    center: np.ndarray = field(default_factory=lambda: np.zeros(2))
    r: float = 0.0
    start: float = 0.0      # rad
    span: float = 0.0       # rad (ccw)
    rms: float = 0.0
    pkpk: float = 0.0       # form deviation, px
    n: int = 0


def fit_edge_arc(gray, p1, p2, p3, halfw, clip=None) -> CircleFit:
    init = circle_from_3(p1, p2, p3)
    if init is None:
        return CircleFit(False, "Points are on a straight line")
    center, r = init
    pts, err = None, ""
    widths = [halfw, max(halfw * 0.5, 3.0), 2.0, 1.5]
    xs = [p[0] for p in (p1, p2, p3)]
    ys = [p[1] for p in (p1, p2, p3)]
    for wdt in widths:
        start, span = _arc_span(center, p1, p2, p3)
        if pts is None:
            # candidates: the arc lies within the circle's box and near the clicked points
            box_r = r + wdt + 2
            bx0 = max(center[0] - box_r, min(xs) - 2 * box_r)
            by0 = max(center[1] - box_r, min(ys) - 2 * box_r)
            bx1 = min(center[0] + box_r, max(xs) + 2 * box_r)
            by1 = min(center[1] + box_r, max(ys) + 2 * box_r)
            pts, err = edge_points_in_box(gray, bx0, by0, bx1, by1, clip)
            if err:
                return CircleFit(False, err)
        rel = pts - center
        dist = np.hypot(rel[:, 0], rel[:, 1])
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        sel = (np.abs(dist - r) <= wdt) & (((ang - start) % (2 * math.pi)) <= span)
        q = pts[sel]
        if len(q) < 6:
            return CircleFit(False, "No arc edge found along the selection")
        center, r = fit_circle(q)
        if r > 1e5:
            return CircleFit(False, "Edge is straight here (no radius)")
    # final robust pass
    for _ in range(3):
        res = np.hypot(*(q - center).T) - r
        mad = 1.4826 * np.median(np.abs(res - np.median(res)))
        keep = np.abs(res) <= max(3 * mad, 0.35)
        if keep.all() or keep.sum() < 6:
            break
        q = q[keep]
        center, r = fit_circle(q)
    res = np.hypot(*(q - center).T) - r
    start, span = _arc_span(center, p1, p2, p3)
    if span < math.radians(MIN_ARC_DEG):
        return CircleFit(False, f"Arc too short ({math.degrees(span):.0f}°) – the edge is nearly straight here; "
                                "click start, middle and end of the rounded part")
    return CircleFit(True, "", center, r, start, span,
                     float(np.sqrt(np.mean(res ** 2))), float(res.max() - res.min()), len(q))


# ---------------------------------------------------------------------------
# Automatic profile analysis
# ---------------------------------------------------------------------------
AUTO_TOL = 0.8          # px, max deviation of contour points from a fitted line / arc
AUTO_DP_EPS = 0.6       # px, polygon simplification
MIN_RADIUS_PX = 2.5     # smaller roundings are reported as sharp corners
MIN_ANGLE_DEV = 1.5     # deg, smaller direction changes are not reported as angles
PARALLEL_DEG = 2.0      # deg, edges this close to parallel get a distance
TANGENT_DEV = 0.4       # px, arc points must be this far off the neighbouring straight edges


def _refine_contour(gb, P, closed):
    """Move pixel contour points onto the sub-pixel edge (local mid-grey crossing along the normal)."""
    N = len(P)
    idx = np.arange(N)
    k = 3
    if closed:
        ip, inx = (idx - k) % N, (idx + k) % N
    else:
        ip, inx = np.clip(idx - k, 0, N - 1), np.clip(idx + k, 0, N - 1)
    t = P[inx] - P[ip]
    ln = np.hypot(t[:, 0], t[:, 1])
    ln[ln == 0] = 1
    t /= ln[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    offs = np.arange(-4.0, 4.001, 0.25)
    out = np.empty_like(P)
    ok = np.zeros(N, bool)
    for s in range(0, N, 30000):          # cv2.remap map size limit
        e = min(N, s + 30000)
        X = (P[s:e, 0:1] + offs[None, :] * n[s:e, 0:1]).astype(np.float32)
        Y = (P[s:e, 1:2] + offs[None, :] * n[s:e, 1:2]).astype(np.float32)
        prof = cv2.remap(gb, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        lo, hi = prof.min(axis=1), prof.max(axis=1)
        sgn = prof - ((lo + hi) / 2)[:, None]
        sc = (sgn[:, :-1] < 0) != (sgn[:, 1:] < 0)
        centre = (len(offs) - 1) / 2
        cost = np.where(sc, np.abs(np.arange(len(offs) - 1) + 0.5 - centre), np.inf)
        j = np.argmin(cost, axis=1)
        r = np.arange(e - s)
        good = np.isfinite(cost[r, j]) & (hi - lo >= MIN_CONTRAST)
        a, b = sgn[r, j], sgn[r, j + 1]
        den = a - b
        den[den == 0] = 1
        off = offs[j] + (a / den) * 0.25
        out[s:e] = P[s:e] + np.where(good, off, 0.0)[:, None] * n[s:e]
        ok[s:e] = good
    return out, ok


def _dp_indices(P, eps):
    """Douglas-Peucker simplification, returns indices of kept points."""
    keep = np.zeros(len(P), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, d = P[i], P[j] - P[i]
        L = math.hypot(d[0], d[1])
        seg = P[i + 1:j]
        if L < 1e-9:
            dist = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            dist = np.abs(d[0] * (seg[:, 1] - a[1]) - d[1] * (seg[:, 0] - a[0])) / L
        m = int(np.argmax(dist))
        if dist[m] > eps:
            m += i + 1
            keep[m] = True
            stack += [(i, m), (m, j)]
    return np.nonzero(keep)[0]


def _line_dev(Q):
    c = Q.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((Q - c).T))
    return float(np.abs((Q - c) @ v[:, 0]).max())


def _arc_dev(Q):
    c, r = fit_circle(Q)
    return float(np.abs(np.hypot(Q[:, 0] - c[0], Q[:, 1] - c[1]) - r).max()), c, r


def _segment(P):
    """Split an ordered point run into maximal straight ('line') and circular ('arc') pieces."""
    V = _dp_indices(P, AUTO_DP_EPS)
    if len(V) < 2:
        return []
    segs = []
    s0, e, kind = V[0], V[1], "line"
    for k in range(1, len(V) - 1):
        nxt = V[k + 1]
        Q = P[s0:nxt + 1]
        if _line_dev(Q) <= AUTO_TOL:
            e, kind = nxt, "line"
            continue
        if len(Q) >= 6:
            dev, c, r = _arc_dev(Q)
            # a "circle" through an almost straight piece is a line with rounded ends, not an arc
            if dev <= AUTO_TOL and r < 1e4 and _arc_span_of(Q, c) >= math.radians(10):
                e, kind = nxt, "arc"
                continue
        segs.append((s0, e, kind))
        s0, e, kind = e, nxt, "line"
    segs.append((s0, e, kind))
    return segs


def _arc_span_of(Q, c):
    a = np.unwrap(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    return abs(a[-1] - a[0])


@dataclass
class AutoResult:
    lines: list = field(default_factory=list)      # (a, b, end0, end1): fit points + full edge ends
    angles: list = field(default_factory=list)     # (a1, b1, a2, b2)
    radii: list = field(default_factory=list)      # (p1, p2, p3)
    distances: list = field(default_factory=list)  # (a1, b1, a2, b2)
    corners: int = 0                               # sharp corners (no measurable radius)
    error: str = ""


def auto_measure(gray, crop, ppm) -> AutoResult:
    """Finds every straight edge, rounded edge and corner of the silhouette inside crop."""
    x0, y0, w, h = crop
    sub = gray[y0:y0 + h, x0:x0 + w]
    gb = cv2.GaussianBlur(sub, (0, 0), EDGE_BLUR_SIGMA)
    lo, hi = np.percentile(gb, [2, 98])
    if hi - lo < MIN_CONTRAST:
        return AutoResult(error="No part in view (no contrast)")
    dark = (gb < 0.5 * (lo + hi)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    min_area = max(100.0, 0.05 * ppm * ppm)                  # ignore dust (< 0.05 mm²)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[lab].astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    margin = 3
    cz = 0.06 * min(w, h)            # the lit window has dark rounded corners: skip them
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)

    runs = []                         # (points, closed)
    for c in contours:
        P = c[:, 0, :].astype(np.float64)
        if len(P) < 15:
            continue
        Pr, ok = _refine_contour(gb, P, True)
        inside = ((P[:, 0] > margin) & (P[:, 0] < w - 1 - margin) &
                  (P[:, 1] > margin) & (P[:, 1] < h - 1 - margin))
        dcorner = np.min(np.hypot(P[:, None, 0] - corners[None, :, 0],
                                  P[:, None, 1] - corners[None, :, 1]), axis=1)
        valid = ok & inside & (dcorner > cz)
        Pr = Pr + [x0, y0]
        if valid.all():
            # closed outline: start at a corner so no edge is split in two
            V = _dp_indices(np.vstack([Pr, Pr[:1]]), AUTO_DP_EPS)
            st = V[1] if len(V) > 2 else 0
            Pr = np.roll(Pr, -st, axis=0)
            runs.append((np.vstack([Pr, Pr[:1]]), True))
            continue
        i0 = int(np.argmin(valid))
        V = np.roll(valid, -i0)
        Q = np.roll(Pr, -i0, axis=0)
        edges = np.flatnonzero(np.diff(np.r_[0, V.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 10:
                runs.append((Q[a:b], False))

    res = AutoResult()
    min_line = max(8.0, 0.25 * ppm)
    trim_px = 2
    for P, closed in runs:
        segs = _segment(P)
        # straight-line model (centre, normal) of every line piece, for separating arcs from lines
        models = []
        for i0, i1, kind in segs:
            Q = P[i0:i1 + 1]
            if kind == "line" and len(Q) >= 5:
                c = Q.mean(axis=0)
                w_, v_ = np.linalg.eigh(np.cov((Q - c).T))
                models.append((c, v_[:, 0]))
            else:
                models.append(None)
        items = []          # sequence along the outline: ("line", data) / ("arc", data) / ("corner"|"short", None)
        ns = len(segs)
        for s, (i0, i1, kind) in enumerate(segs):
            Q = P[i0:i1 + 1]
            if kind == "line":
                L = math.hypot(*(Q[-1] - Q[0]))
                if L < min_line:
                    items.append(("short", None))
                    continue
                m = max(trim_px, int(0.1 * len(Q)))
                items.append(("line", (tuple(Q[m]), tuple(Q[-1 - m]), Q[-1] - Q[0], tuple(Q[0]), tuple(Q[-1]))))
                continue
            # arc: take the contour around it and keep only points clearly off the neighbouring
            # straight edges - the fuzzy tangent zones (and line points the arc absorbed) drop out
            K = 15
            lo_i, hi_i = max(0, i0 - K), min(len(P) - 1, i1 + K)
            Qx = P[lo_i:hi_i + 1]
            sel = np.ones(len(Qx), bool)
            neighbours = [s - 1, s + 1]
            if closed:
                neighbours = [(s - 1) % ns, (s + 1) % ns]
            for nb in neighbours:
                if 0 <= nb < ns and nb != s and models[nb] is not None:
                    c, nrm = models[nb]
                    sel &= np.abs((Qx - c) @ nrm) > TANGENT_DEV
            Qa = Qx[sel]
            if len(Qa) < 5:
                items.append(("corner", None))
                continue
            dev, c, r = _arc_dev(Qa)
            span = math.degrees(_arc_span_of(Qa, c))
            if r < MIN_RADIUS_PX:
                items.append(("corner", None))
                continue
            if span < MIN_ARC_DEG + 5:
                items.append(("short", None))
                continue
            items.append(("arc", (tuple(Qa[0]), tuple(Qa[len(Qa) // 2]), tuple(Qa[-1]))))
        lines = [d for k, d in items if k == "line"]
        res.lines += [(a, b, e0, e1) for a, b, _, e0, e1 in lines]
        res.radii += [d for k, d in items if k == "arc"]
        res.corners += sum(1 for k, _ in items if k == "corner")
        # angles between consecutive straight edges (arcs / small corner pieces may lie between them)
        idx = [i for i, (k, _) in enumerate(items) if k == "line"]
        pairs = list(zip(idx, idx[1:]))
        if closed and len(idx) > 2:
            pairs.append((idx[-1], idx[0]))
        for i, j in pairs:
            (a1, b1, d1, _, _), (a2, b2, d2, _, _) = items[i][1], items[j][1]
            turn = math.degrees(math.acos(np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2)), -1, 1)))
            if turn >= MIN_ANGLE_DEV:
                res.angles.append((a1, b1, a2, b2))

    # distances between (nearly) parallel edges facing each other
    L = [(np.array(a), np.array(b)) for a, b, _, _ in res.lines]
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            a1, b1 = L[i]
            a2, b2 = L[j]
            d1 = (b1 - a1) / np.linalg.norm(b1 - a1)
            d2 = (b2 - a2) / np.linalg.norm(b2 - a2)
            if math.degrees(math.acos(min(1.0, abs(float(d1 @ d2))))) > PARALLEL_DEG:
                continue
            nrm = np.array([-d1[1], d1[0]])
            dist = abs(float((0.5 * (a2 + b2) - a1) @ nrm))
            if dist < max(5.0, 0.2 * ppm):
                continue
            t1 = sorted([0.0, float((b1 - a1) @ d1)])
            t2 = sorted([float((a2 - a1) @ d1), float((b2 - a1) @ d1)])
            overlap = min(t1[1], t2[1]) - max(t1[0], t2[0])
            if overlap < 0.3 * min(t1[1] - t1[0], t2[1] - t2[0]):
                continue
            res.distances.append((tuple(a1), tuple(b1), tuple(a2), tuple(b2)))
    return res


# ---------------------------------------------------------------------------
# Lit area (crop) detection
# ---------------------------------------------------------------------------
def detect_lit_area(gray: np.ndarray, inset: int = 10):
    """Bounding rect (x, y, w, h) of the back-lit region."""
    g = cv2.GaussianBlur(gray.astype(np.uint8), (0, 0), 3)
    thr, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = gray.shape
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.01 * H * W]
    if not big:
        return None
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in big)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in big)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in big)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in big)
    x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
    if x1 - x0 < 50 or y1 - y0 < 50:
        return None
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


# ---------------------------------------------------------------------------
# Millimetre paper calibration
# ---------------------------------------------------------------------------
@dataclass
class GridResult:
    ok: bool
    error: str = ""
    pitch1: float = 0.0     # px per mm along grid axis 1
    pitch2: float = 0.0
    angle1: float = 0.0     # deg, direction of grid axis 1 relative to image x
    angle2: float = 0.0
    strength: float = 0.0   # peak / background ratio

    @property
    def px_per_mm(self):
        return 0.5 * (self.pitch1 + self.pitch2)


def _refine_peak(mag, iy, ix):
    """Parabolic sub-bin refinement on log magnitude."""
    H, W = mag.shape

    def para(m1, m0, p1):
        den = m1 - 2 * m0 + p1
        return 0.0 if den == 0 else 0.5 * (m1 - p1) / den

    l = np.log(mag + 1e-12)
    dx = para(l[iy, (ix - 1) % W], l[iy, ix], l[iy, (ix + 1) % W])
    dy = para(l[(iy - 1) % H, ix], l[iy, ix], l[(iy + 1) % H, ix])
    return iy + dy, ix + dx


def measure_grid(gray: np.ndarray, min_pitch=5.0, max_pitch=60.0) -> GridResult:
    """Find the period (px) of a square grid (mm paper) via 2-D FFT."""
    g = gray.astype(np.float64)
    h, w = g.shape
    if h < 64 or w < 64:
        return GridResult(False, "Area too small")
    g = g - cv2.GaussianBlur(g, (0, 0), max_pitch)          # remove illumination
    win = np.outer(np.hanning(h), np.hanning(w))
    N = 2048
    F = np.fft.fftshift(np.abs(np.fft.fft2(g * win, s=(N, N))))
    c = N // 2
    fy, fx = np.mgrid[-c:N - c, -c:N - c] / N
    fr = np.hypot(fx, fy)
    band = (fr >= 1 / max_pitch) & (fr <= 1 / min_pitch) & ((fy > 0) | ((fy == 0) & (fx > 0)))
    M = np.where(band, F, 0.0)
    bg = np.median(F[band])

    def peak_at(mask):
        mm = np.where(mask, M, 0.0)
        iy, ix = np.unravel_index(int(np.argmax(mm)), mm.shape)
        return iy, ix, mm[iy, ix]

    iy, ix, v1 = peak_at(band)
    # if this is the 2nd harmonic, the fundamental at half frequency is also strong
    hy, hx = int(round(c + (iy - c) / 2)), int(round(c + (ix - c) / 2))
    if 1 / max_pitch <= fr[hy, hx]:
        win_ = F[hy - 3:hy + 4, hx - 3:hx + 4]
        if win_.max() > 0.35 * v1:
            oy, ox = np.unravel_index(int(np.argmax(win_)), win_.shape)
            iy, ix, v1 = hy - 3 + oy, hx - 3 + ox, win_.max()
    ry, rx = _refine_peak(F, iy, ix)
    f1 = np.array([(rx - c) / N, (ry - c) / N])
    a1 = math.atan2(f1[1], f1[0])
    # second axis: roughly perpendicular
    ang = np.arctan2(fy, fx)
    dang = np.abs(((ang - a1) + math.pi / 2) % math.pi - math.pi / 2)   # angle between line directions
    perp = band & (dang > math.radians(60))
    r1 = np.hypot(*f1)
    perp &= np.abs(fr - r1) < 0.25 * r1
    iy2, ix2, v2 = peak_at(perp)
    if v2 <= 0:
        return GridResult(False, "Grid not found")
    ry2, rx2 = _refine_peak(F, iy2, ix2)
    f2 = np.array([(rx2 - c) / N, (ry2 - c) / N])
    strength = min(v1, v2) / bg
    if strength < 8:
        return GridResult(False, f"Grid not found (signal too weak, {strength:.1f})")
    p1 = 1 / np.hypot(*f1)
    p2 = 1 / np.hypot(*f2)
    return GridResult(True, "", p1, p2, math.degrees(a1),
                      math.degrees(math.atan2(f2[1], f2[0])), strength)
