"""Synthetic back-lit images with known geometry (dark part on a bright background)."""
import math

import cv2
import numpy as np

BG, FG = 220.0, 30.0


def finish(cover, blur=0.8, noise=1.0, seed=0):
    """cover: 0..1 fraction of each pixel covered by the part -> grey image (float32)."""
    g = BG + (FG - BG) * cover
    g = cv2.GaussianBlur(g, (0, 0), blur)
    g = g + np.random.default_rng(seed).normal(0, noise, g.shape)
    return g.astype(np.float32)


def supersampled(mask_fn, W, H, S=8):
    """Pixel coverage of the region where mask_fn(x, y) is True, x/y in pixel coordinates
    (pixel i covers [i-0.5, i+0.5))."""
    ys, xs = np.mgrid[0:H * S, 0:W * S].astype(np.float64)
    x = (xs + 0.5) / S - 0.5
    y = (ys + 0.5) / S - 0.5
    m = mask_fn(x, y).astype(np.float32)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)


def vertical_edge(x_edge, W=600, H=400):
    """Part fills x < x_edge, exact sub-pixel coverage."""
    i = np.arange(W, dtype=np.float64)
    col = np.clip(x_edge - (i - 0.5), 0, 1)
    return finish(np.tile(col, (H, 1)))


def band(y0, y1, W=600, H=700):
    """Part fills y0 < y < y1 (two parallel horizontal edges)."""
    j = np.arange(H, dtype=np.float64)
    row = np.clip(np.minimum(j + 0.5, y1) - np.maximum(j - 0.5, y0), 0, 1)
    return finish(np.tile(row[:, None], (1, W)))


def tilted_edge(angle_deg, W=500, H=400):
    """Part fills one side of a straight edge through the image centre at angle_deg (image x axis)."""
    a = math.radians(angle_deg)
    cx, cy = W / 2, H / 2
    return finish(supersampled(lambda x, y: (-(x - cx) * math.sin(a) + (y - cy) * math.cos(a)) > 0, W, H))


def disk(cx, cy, r, W=800, H=600):
    return finish(supersampled(lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r, W, H))


def part(W=1920, H=1080):
    """Stepped shaft with a pointed tip (included angle 87.66°), rounded shoulders (r 40 / 60 px),
    and a collar."""
    S = 4
    img = np.full((H * S, W * S), 1, np.uint8)
    poly = np.array([[200, 400], [900, 400], [960, 300], [1500, 300], [1750, 540], [1500, 780],
                     [960, 780], [900, 680], [200, 680]], np.float64) * S
    cv2.fillPoly(img, [poly.astype(np.int32)], 0)
    for c, r in (((900, 400), 40), ((900, 680), 40), ((1500, 300), 60), ((1500, 780), 60)):
        cv2.circle(img, (c[0] * S, c[1] * S), r * S, 0, -1)
    cv2.rectangle(img, (420 * S, 360 * S), (620 * S, 720 * S), 0, -1)
    cover = 1 - cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    return finish(cover, blur=1.0, noise=1.5)


PART_CLIP = (100, 150, 1750, 800)


def comb(W=1920, H=1080):
    """A bar with 6 teeth (120 px wide, 120 px gaps): many facing parallel edges."""
    img = np.zeros((H, W), np.float32)
    cv2.rectangle(img, (200, 600), (1700, 800), 1, -1)
    for k in range(6):
        x = 260 + k * 240
        cv2.rectangle(img, (x, 300), (x + 119, 600), 1, -1)
    return finish(img, blur=1.0)


def mm_paper(ppm, angle_deg, thin_contrast=0.4, W=900, H=600, blur=1.0, noise=2.0, seed=0, medium=True):
    """Millimetre paper seen with back light: thin 1 mm lines, medium 5 mm, bold 10 mm lines."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    a = math.radians(angle_deg)
    img = np.ones((H, W))
    for phi, off in ((a, 0.37), (a + math.pi / 2, 0.71)):
        u = (x * math.cos(phi) + y * math.sin(phi)) / ppm + off
        k = np.rint(u)
        d = np.abs(u - k) * ppm
        bold = k % 10 == 0
        med = (k % 5 == 0) & ~bold & medium
        w = np.where(bold, 0.3, np.where(med, 0.15, 0.08)) * ppm
        c = np.where(bold, 0.7, np.where(med, 0.5, thin_contrast))
        cov = np.minimum(np.clip(w / 2 - d + 0.5, 0, 1), np.minimum(w, 1.0))
        img *= 1 - c * cov
    img = 200 * img * (1 + 0.15 * (x / W) - 0.1 * (y / H))
    img = cv2.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.float32)
