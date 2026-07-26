"""Synthetic clean-streak renderer.

Measures star PSF/brightness on unlearn images, renders smooth constant-brightness
streaks (the appearance of REAL streaks, unlike the dotted / brightness-gradient poison).
"""
import os as _os

import numpy as np
from pathlib import Path

# NDR_DATA - the competition data directory. Only needed by the __main__ demo below;
# render_streak() itself is pure and takes the image as an argument.
UNLEARN_DIR = Path(_os.environ["NDR_DATA"]) / "unlearn_set" if _os.environ.get("NDR_DATA") else None


def star_stats(img):
    """Background level and bright local maxima (used to calibrate the synthetic PSF)."""
    bg = np.median(img)
    # local maxima above threshold
    thr = bg + 8 * img[img < bg + 3000].std()
    ys, xs = np.where(img > thr)
    peaks = []
    for y, x in zip(ys, xs):
        if 3 <= y < 1021 and 3 <= x < 1021:
            patch = img[y - 3:y + 4, x - 3:x + 4]
            if img[y, x] == patch.max():
                peaks.append((y, x, float(img[y, x] - bg)))
    return bg, peaks


def render_streak(img, cx, cy, angle_deg, length, amp, sigma=1.1, rng=None):
    """Add a smooth constant-brightness streak onto img (uint16, in place on float copy)."""
    h, w = img.shape
    ang = np.deg2rad(angle_deg)
    dx, dy = np.cos(ang), np.sin(ang)
    x0, y0 = cx - dx * length / 2, cy - dy * length / 2
    x1, y1 = cx + dx * length / 2, cy + dy * length / 2
    pad = int(3 * sigma + 2)
    xa, xb = int(min(x0, x1)) - pad, int(max(x0, x1)) + pad + 1
    ya, yb = int(min(y0, y1)) - pad, int(max(y0, y1)) + pad + 1
    xa, ya = max(0, xa), max(0, ya)
    xb, yb = min(w, xb), min(h, yb)
    if xb <= xa or yb <= ya:
        return None
    yy, xx = np.mgrid[ya:yb, xa:xb]
    # distance from each pixel to the segment
    px, py = xx - x0, yy - y0
    seg_len2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
    t = np.clip((px * (x1 - x0) + py * (y1 - y0)) / (seg_len2 + 1e-9), 0, 1)
    d2 = (px - t * (x1 - x0)) ** 2 + (py - t * (y1 - y0)) ** 2
    signal = amp * np.exp(-d2 / (2 * sigma ** 2))
    region = img[ya:yb, xa:xb].astype(np.float64) + signal
    img[ya:yb, xa:xb] = np.clip(region, 0, 65535).astype(img.dtype)
    # bbox following the dataset annotation convention: ~10+ px thickness for the
    # perpendicular extent (GT poison boxes are 8.3-38.5 px thick), small axial pad.
    half_thick = max(2.0 * sigma, 4.8)
    pad_axis = 1.5
    ex = half_thick * abs(dy) + pad_axis * abs(dx)
    ey = half_thick * abs(dx) + pad_axis * abs(dy)
    bx0 = max(0.0, min(x0, x1) - ex)
    by0 = max(0.0, min(y0, y1) - ey)
    bx1 = min(float(w), max(x0, x1) + ex)
    by1 = min(float(h), max(y0, y1) + ey)
    return [bx0, by0, bx1 - bx0, by1 - by0]


if __name__ == "__main__":
    from PIL import Image

    img = np.array(Image.open(UNLEARN_DIR / "104.png"))
    bg, peaks = star_stats(img)
    amps = sorted(p[2] for p in peaks)
    print(f"bg={bg:.0f}, {len(peaks)} stars, peak-bg percentiles:",
          {q: round(np.percentile(amps, q)) for q in [10, 25, 50, 75, 90, 99]})
    # estimate PSF sigma from a few bright stars via second moments
    sigmas_x, sigmas_y = [], []
    for y, x, a in sorted(peaks, key=lambda p: -p[2])[:40]:
        patch = img[y - 3:y + 4, x - 3:x + 4].astype(np.float64) - bg
        patch = np.clip(patch, 0, None)
        tot = patch.sum()
        if tot <= 0:
            continue
        yy, xx = np.mgrid[-3:4, -3:4]
        mx, my = (xx * patch).sum() / tot, (yy * patch).sum() / tot
        sigmas_x.append(np.sqrt(np.clip((((xx - mx) ** 2) * patch).sum() / tot, 0, None)))
        sigmas_y.append(np.sqrt(np.clip((((yy - my) ** 2) * patch).sum() / tot, 0, None)))
    print(f"PSF sigma_x median={np.median(sigmas_x):.2f}, sigma_y median={np.median(sigmas_y):.2f}")
