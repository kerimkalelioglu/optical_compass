"""Measurement objects: geometry is kept in full-frame pixels, values are shown in mm."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF

import vision as V

BAND_HALF_WIDTH = 8.0     # px, search band around the clicked edge
AUTO_BAND_HALF_WIDTH = 3.0

# one colour per measurement type, readable both on the dark silhouette and the bright background
COL_EDGE = QColor(70, 160, 255)       # blue
COL_ANGLE = QColor(255, 150, 40)      # orange
COL_RADIUS = QColor(205, 110, 255)    # purple
COL_DISTANCE = QColor(60, 220, 110)   # green
COL_POINTS = QColor(255, 90, 190)     # pink
COL_CLICK = QColor(255, 60, 200)      # clicks of a measurement in progress
COL_ERR = QColor(255, 40, 40)
COL_TEXT = QColor(255, 255, 255)
COL_TEXT_BG = QColor(0, 0, 0, 170)

# drawing states
NORMAL, SELECTED, DIM = 0, 1, 2
DIM_ALPHA = 0.3           # opacity of the other measurements while one is selected
HIT_TOLERANCE = 8.0       # screen px, clicking this close to a measurement selects it


# Edge fits of the current image, shared between measurements: Auto measure creates edge, angle and
# distance measurements on the same edges, which would otherwise be fitted several times per frame.
_line_cache: dict = {}


def new_frame():
    """Call whenever the image the measurements are fitted to changes."""
    _line_cache.clear()


def fit_line(gray, a, b, halfw, clip):
    key = (tuple(map(float, a)), tuple(map(float, b)), halfw, None if clip is None else tuple(clip))
    lf = _line_cache.get(key)
    if lf is None:
        lf = _line_cache[key] = V.fit_edge_line(gray, a, b, halfw, clip)
    return lf


def fmt_mm(px, ppm):
    return f"{px / ppm:.3f} mm"


_placed_labels: list[QRectF] = []


def begin_labels():
    """Call at the start of every repaint: labels placed afterwards avoid each other."""
    _placed_labels.clear()


def _free_rect(r: QRectF) -> QRectF:
    if not any(r.intersects(q) for q in _placed_labels):
        return r
    step = r.height() + 2
    for k in range(1, 12):           # try below / above alternately, moving further out
        for sgn in (1, -1):
            c = r.translated(0, sgn * k * step)
            if not any(c.intersects(q) for q in _placed_labels):
                return c
    return r


def _with_alpha(c: QColor, a: float) -> QColor:
    c = QColor(c)
    c.setAlphaF(c.alphaF() * a)
    return c


def draw_label(p: QPainter, pos: QPointF, text: str, color=COL_TEXT, offset=(8, -8),
               border: QColor | None = None, opacity=1.0) -> QRectF:
    """Text on a dark rounded box; returns the box (screen coordinates)."""
    font = QFont("Segoe UI", 9)
    font.setBold(True)
    p.setFont(font)
    fm = QFontMetricsF(font)
    lines = text.split("\n")
    w = max(fm.horizontalAdvance(t) for t in lines) + 8
    h = fm.height() * len(lines) + 4
    r0 = QRectF(pos.x() + offset[0], pos.y() + offset[1] - h, w, h)
    r = _free_rect(r0)
    _placed_labels.append(r)
    if r != r0:
        # leader line from the moved label back to its point
        p.setPen(pen(_with_alpha(QColor(255, 255, 255, 140), opacity), 1))
        p.drawLine(pos, QPointF(r.left(), r.center().y()))
    p.setPen(pen(border, 1.5) if border is not None else Qt.NoPen)
    p.setBrush(_with_alpha(COL_TEXT_BG, opacity))
    p.drawRoundedRect(r, 3, 3)
    p.setPen(_with_alpha(color, opacity))
    for i, t in enumerate(lines):
        p.drawText(QPointF(r.left() + 4, r.top() + 2 + fm.ascent() + i * fm.height()), t)
    p.setBrush(Qt.NoBrush)
    return r


def pen(color, width=1.5, style=Qt.SolidLine):
    pn = QPen(color, width, style)
    pn.setCosmetic(True)
    return pn


def draw_cross(p, s: QPointF, size=4):
    p.drawLine(QPointF(s.x() - size, s.y()), QPointF(s.x() + size, s.y()))
    p.drawLine(QPointF(s.x(), s.y() - size), QPointF(s.x(), s.y() + size))


def _seg_distance(s: QPointF, a: QPointF, b: QPointF) -> float:
    dx, dy = b.x() - a.x(), b.y() - a.y()
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((s.x() - a.x()) * dx + (s.y() - a.y()) * dy) / L2))
    return math.hypot(s.x() - (a.x() + t * dx), s.y() - (a.y() + t * dy))


class Measurement:
    kind = "Measurement"
    color = COL_EDGE
    n_clicks = 0                    # 0 = open-ended (polyline)

    def __init__(self, pts, number, auto=False):
        self.pts = [tuple(map(float, q)) for q in pts]
        self.number = number
        self.auto = auto            # created by "Auto measure" (replaced on the next run)
        # auto points lie exactly on the edge, so a narrow search band is enough
        self.halfw = AUTO_BAND_HALF_WIDTH if auto else BAND_HALF_WIDTH
        self.ok = True
        self.error = ""
        self._state = NORMAL
        self._hit_segs: list[tuple[QPointF, QPointF]] = []    # screen geometry of the last drawing
        self._hit_rects: list[QRectF] = []

    def update(self, gray, clip):
        pass

    def summary(self, ppm) -> str:
        return ""

    def details(self, ppm) -> str:
        return self.summary(ppm)

    def title(self, ppm):
        s = f"#{self.number} {self.kind}: "
        return s + (self.summary(ppm) if self.ok else f"ERROR - {self.error}")

    # ------------------------------------------------------------ drawing
    def draw(self, p: QPainter, view, ppm, state=NORMAL):
        self._state = state
        self._hit_segs, self._hit_rects = [], []
        if not self.ok:
            self._draw_error(p, view)
        else:
            self._draw(p, view, ppm)

    def _draw(self, p, view, ppm):
        pass

    def _col(self, base=None) -> QColor:
        c = QColor(self.color if base is None else base)
        if self._state == SELECTED:
            c = c.lighter(125)
        return _with_alpha(c, DIM_ALPHA if self._state == DIM else 1.0)

    def _pen(self, width, style=Qt.SolidLine, base=None):
        return pen(self._col(base), width * (1.7 if self._state == SELECTED else 1.0), style)

    def _halo(self, p, width):
        """Dark outline under a selected measurement, so it stands out on any background."""
        if self._state == SELECTED:
            p.setPen(pen(QColor(0, 0, 0, 150), width * 1.7 + 3))
            return True
        return False

    def _line(self, p, a: QPointF, b: QPointF, width=2.0, style=Qt.SolidLine, hit=True):
        if style == Qt.SolidLine and self._halo(p, width):
            p.drawLine(a, b)
        p.setPen(self._pen(width, style))
        p.drawLine(a, b)
        if hit:
            self._hit_segs.append((a, b))

    def _polyline(self, p, pts: list[QPointF], width=2.0, style=Qt.SolidLine, hit=True):
        poly = QPolygonF(pts)
        if style == Qt.SolidLine and self._halo(p, width):
            p.drawPolyline(poly)
        p.setPen(self._pen(width, style))
        p.drawPolyline(poly)
        if hit:
            self._hit_segs += list(zip(pts, pts[1:]))

    def _label(self, p, pos: QPointF, text, offset=(8, -8), base=None):
        col = self._col(base)
        r = draw_label(p, pos, text, QColor(col.red(), col.green(), col.blue()), offset,
                       border=col if self._state == SELECTED else None,
                       opacity=DIM_ALPHA if self._state == DIM else 1.0)
        self._hit_rects.append(r)

    def hit_distance(self, s: QPointF) -> float:
        """Screen distance from s to this measurement as last drawn (0 on a label)."""
        if any(r.adjusted(-2, -2, 2, 2).contains(s) for r in self._hit_rects):
            return 0.0
        return min((_seg_distance(s, a, b) for a, b in self._hit_segs), default=math.inf)

    def _draw_error(self, p, view):
        p.setPen(self._pen(1, base=COL_ERR))
        for q in self.pts:
            s = view.to_screen(q)
            draw_cross(p, s, 3)
            self._hit_segs.append((s, s))
        self._label(p, view.to_screen(self.pts[-1]), f"#{self.number} {self.error}", base=COL_ERR)

    def _draw_fit(self, p, view, lf: V.LineFit, width=2.0):
        self._line(p, view.to_screen(lf.p0()), view.to_screen(lf.p1()), width)


# ---------------------------------------------------------------------------
class PolylineM(Measurement):
    kind = "Points"
    color = COL_POINTS
    n_clicks = 0

    def summary(self, ppm):
        segs = [math.dist(self.pts[i], self.pts[i + 1]) for i in range(len(self.pts) - 1)]
        s = ", ".join(f"{d / ppm:.3f}" for d in segs) + " mm"
        angs = self.angles()
        if angs:
            s += "; " + ", ".join(f"{a:.2f}°" for a in angs)
        return s

    def details(self, ppm):
        out = []
        for i in range(len(self.pts) - 1):
            a, b = self.pts[i], self.pts[i + 1]
            out.append(f"P{i + 1}-P{i + 2}: {math.dist(a, b) / ppm:.3f} mm "
                       f"(dX {abs(b[0] - a[0]) / ppm:.3f}, dY {abs(b[1] - a[1]) / ppm:.3f})")
        for i, a in enumerate(self.angles()):
            out.append(f"Angle at P{i + 2}: {a:.2f}°")
        return "\n".join(out)

    def angles(self):
        out = []
        for i in range(1, len(self.pts) - 1):
            v1 = np.subtract(self.pts[i - 1], self.pts[i])
            v2 = np.subtract(self.pts[i + 1], self.pts[i])
            n = np.linalg.norm(v1) * np.linalg.norm(v2)
            out.append(0.0 if n == 0 else math.degrees(math.acos(np.clip(v1 @ v2 / n, -1, 1))))
        return out

    def _draw(self, p, view, ppm):
        sp = [view.to_screen(q) for q in self.pts]
        self._polyline(p, sp, 1.5)
        p.setPen(self._pen(1.5))
        for s in sp:
            draw_cross(p, s, 4)
        for i in range(len(sp) - 1):
            mid = (sp[i] + sp[i + 1]) / 2
            d = math.dist(self.pts[i], self.pts[i + 1]) / ppm
            self._label(p, mid, f"{d:.3f} mm")
        for i, a in enumerate(self.angles()):
            self._label(p, sp[i + 1], f"∠ {a:.2f}°", offset=(8, 22))
        self._label(p, sp[0], f"#{self.number}", offset=(-30, -6))


# ---------------------------------------------------------------------------
class EdgeLineM(Measurement):
    kind = "Edge"
    color = COL_EDGE
    n_clicks = 2

    def __init__(self, pts, number, auto=False, ends=None):
        super().__init__(pts, number, auto)
        # full extent of the straight edge (auto measure fits only its trimmed middle part)
        self.ends = None if ends is None else [np.asarray(e, float) for e in ends]

    def update(self, gray, clip):
        self.lf = fit_line(gray, self.pts[0], self.pts[1], self.halfw, clip)
        self.ok, self.error = self.lf.ok, self.lf.error

    def angle(self):
        # angle to the image horizontal, 0..180, counter-clockwise as seen on screen
        a = math.degrees(math.atan2(-self.lf.d[1], self.lf.d[0])) % 180.0
        return a

    def length(self):
        if self.ends is not None:
            return abs(float((self.ends[1] - self.ends[0]) @ self.lf.d))
        return self.lf.t1 - self.lf.t0

    def summary(self, ppm):
        return f"length {fmt_mm(self.length(), ppm)}, {self.angle():.2f}° to horizontal"

    def details(self, ppm):
        return (f"{'Straight length' if self.ends is not None else 'Fitted length'}: "
                f"{fmt_mm(self.length(), ppm)}\n"
                f"Angle to horizontal: {self.angle():.3f}°\n"
                f"Straightness (pk-pk): {self.lf.pkpk / ppm * 1000:.1f} µm\n"
                f"Edge points: {self.lf.n}")

    def _draw(self, p, view, ppm):
        lf = self.lf
        if self.ends is not None:
            e0, e1 = (lf.c + lf.d * float((e - lf.c) @ lf.d) for e in self.ends)
            self._line(p, view.to_screen(e0), view.to_screen(e1))
        else:
            self._draw_fit(p, view, lf)
        if self.auto:
            # auto edges: show the length at the middle of the edge
            mid = view.to_screen((lf.p0() + lf.p1()) / 2)
            self._label(p, mid, f"#{self.number}  L {fmt_mm(self.length(), ppm)}", offset=(4, -4))
        else:
            self._label(p, view.to_screen(lf.p1()),
                        f"#{self.number}  L {fmt_mm(self.length(), ppm)}, {self.angle():.2f}°")


# ---------------------------------------------------------------------------
class EdgeAngleM(Measurement):
    kind = "Angle"
    color = COL_ANGLE
    n_clicks = 4

    def update(self, gray, clip):
        self.l1 = fit_line(gray, self.pts[0], self.pts[1], self.halfw, clip)
        self.l2 = fit_line(gray, self.pts[2], self.pts[3], self.halfw, clip)
        for lf in (self.l1, self.l2):
            if not lf.ok:
                self.ok, self.error = False, lf.error
                return
        m1 = np.mean(self.pts[0:2], axis=0)
        m2 = np.mean(self.pts[2:4], axis=0)
        self.ang, self.vertex, self.r1, self.r2 = V.wedge_angle(self.l1, self.l2, m1, m2)
        self.ok, self.error = True, ""

    def summary(self, ppm):
        if self.vertex is None:
            return "edges are parallel (0.00°)"
        return f"{self.ang:.2f}°  (supplement {180 - self.ang:.2f}°)"

    def details(self, ppm):
        if self.vertex is None:
            return "Edges are parallel"
        return (f"Included angle: {self.ang:.3f}°\n"
                f"Supplement: {180 - self.ang:.3f}°\n"
                f"Straightness edge 1: {self.l1.pkpk / ppm * 1000:.1f} µm\n"
                f"Straightness edge 2: {self.l2.pkpk / ppm * 1000:.1f} µm")

    def _draw(self, p, view, ppm):
        self._draw_fit(p, view, self.l1)
        self._draw_fit(p, view, self.l2)
        if self.vertex is None:
            self._label(p, view.to_screen(self.l1.p1()), f"#{self.number}  ∠ parallel")
            return
        X = self.vertex
        for lf, r in ((self.l1, self.r1), (self.l2, self.r2)):
            ends = [lf.p0(), lf.p1()]
            far = max(ends, key=lambda e: (e - X) @ r)
            self._line(p, view.to_screen(X), view.to_screen(far), 1, Qt.DashLine, hit=False)
        # arc marker
        sx = view.to_screen(X)
        rad = 40.0
        a1 = math.atan2(self.r1[1], self.r1[0])
        a2 = math.atan2(self.r2[1], self.r2[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        arc = [QPointF(sx.x() + rad * math.cos(a1 + da * k / 30),
                       sx.y() + rad * math.sin(a1 + da * k / 30)) for k in range(31)]
        self._polyline(p, arc, 1.5)
        am = a1 + da / 2
        lp = QPointF(sx.x() + (rad + 6) * math.cos(am), sx.y() + (rad + 6) * math.sin(am))
        self._label(p, lp, f"#{self.number}  ∠ {self.ang:.2f}°", offset=(0, 0))


# ---------------------------------------------------------------------------
class EdgeDistanceM(Measurement):
    kind = "Distance"
    color = COL_DISTANCE
    n_clicks = 4

    def update(self, gray, clip):
        self.l1 = fit_line(gray, self.pts[0], self.pts[1], self.halfw, clip)
        self.l2 = fit_line(gray, self.pts[2], self.pts[3], self.halfw, clip)
        for lf in (self.l1, self.l2):
            if not lf.ok:
                self.ok, self.error = False, lf.error
                return
        # mean of the two point-to-line distances (symmetric for slightly non-parallel edges)
        m1 = (self.l1.p0() + self.l1.p1()) / 2
        m2 = (self.l2.p0() + self.l2.p1()) / 2
        d12 = abs((m2 - self.l1.c) @ self.l1.normal)
        d21 = abs((m1 - self.l2.c) @ self.l2.normal)
        self.dist = 0.5 * (d12 + d21)
        self.par = V.line_angle_deg(self.l1, self.l2)
        self.m1, self.m2 = m1, m2
        self.ok, self.error = True, ""

    def summary(self, ppm):
        return f"{fmt_mm(self.dist, ppm)}  (parallelism {self.par:.2f}°)"

    def details(self, ppm):
        return (f"Distance between edges: {self.dist / ppm:.4f} mm\n"
                f"Angle between edges: {self.par:.3f}°\n"
                f"Straightness edge 1: {self.l1.pkpk / ppm * 1000:.1f} µm\n"
                f"Straightness edge 2: {self.l2.pkpk / ppm * 1000:.1f} µm")

    def _draw(self, p, view, ppm):
        self._draw_fit(p, view, self.l1)
        self._draw_fit(p, view, self.l2)
        # dimension line from midpoint of edge 2 perpendicular onto edge 1, with end ticks
        foot = self.m2 - self.l1.normal * ((self.m2 - self.l1.c) @ self.l1.normal)
        a, b = view.to_screen(foot), view.to_screen(self.m2)
        self._line(p, a, b, 1.2)
        d = b - a
        L = math.hypot(d.x(), d.y())
        if L > 0:
            t = QPointF(-d.y() / L * 6, d.x() / L * 6)
            for e in (a, b):
                self._line(p, e - t, e + t, 1.2, hit=False)
        self._label(p, (a + b) / 2, f"#{self.number}  ↔ {fmt_mm(self.dist, ppm)}")


# ---------------------------------------------------------------------------
class RadiusM(Measurement):
    kind = "Radius"
    color = COL_RADIUS
    n_clicks = 3

    def update(self, gray, clip):
        self.cf = V.fit_edge_arc(gray, self.pts[0], self.pts[1], self.pts[2], self.halfw, clip)
        self.ok, self.error = self.cf.ok, self.cf.error

    def summary(self, ppm):
        c = self.cf
        return f"R {c.r / ppm:.3f} mm  (Ø {2 * c.r / ppm:.3f}, arc {math.degrees(c.span):.0f}°)"

    def details(self, ppm):
        c = self.cf
        return (f"Radius: {c.r / ppm:.4f} mm\n"
                f"Diameter: {2 * c.r / ppm:.4f} mm\n"
                f"Arc used: {math.degrees(c.span):.1f}°\n"
                f"Form deviation (pk-pk): {c.pkpk / ppm * 1000:.1f} µm\n"
                f"Edge points: {c.n}")

    def _draw(self, p, view, ppm):
        c = self.cf
        # full circle faint (not clickable, it would catch clicks anywhere), used arc bold
        n = 120
        full = [view.to_screen((c.center[0] + c.r * math.cos(2 * math.pi * k / n),
                                c.center[1] + c.r * math.sin(2 * math.pi * k / n))) for k in range(n + 1)]
        self._polyline(p, full, 1, Qt.DotLine, hit=False)
        arc = [view.to_screen((c.center[0] + c.r * math.cos(c.start + c.span * k / 60),
                               c.center[1] + c.r * math.sin(c.start + c.span * k / 60))) for k in range(61)]
        self._polyline(p, arc, 2.5)
        sc = view.to_screen(c.center)
        p.setPen(self._pen(1))
        draw_cross(p, sc, 5)
        am = c.start + c.span / 2
        tip = view.to_screen((c.center[0] + c.r * math.cos(am), c.center[1] + c.r * math.sin(am)))
        self._line(p, sc, tip, 1)
        self._label(p, tip, f"#{self.number}  R {fmt_mm(c.r, ppm)}")


TOOLS = {
    "points": PolylineM,
    "edge": EdgeLineM,
    "angle": EdgeAngleM,
    "distance": EdgeDistanceM,
    "radius": RadiusM,
}

# for the panel: type name -> (plural label, colour), in display order
KINDS = {
    "Edge": ("Edges", COL_EDGE),
    "Angle": ("Angles", COL_ANGLE),
    "Radius": ("Radii", COL_RADIUS),
    "Distance": ("Distances", COL_DISTANCE),
    "Points": ("Points", COL_POINTS),
}
