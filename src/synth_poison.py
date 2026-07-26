"""Synthetic POISON renderers (dotted / comet streaks) + real-poison crop pasting.

Used as additional suppression targets so unlearning generalizes from the 20
instances to the poison *concepts*.
"""
import numpy as np


def render_dotted(img, cx, cy, angle_deg, length, amp, spacing, dot_sigma, rng=None):
    """Dots along a line, like the dotted/dashed poison type. Returns xywh bbox."""
    h, w = img.shape
    ang = np.deg2rad(angle_deg)
    dx, dy = np.cos(ang), np.sin(ang)
    n = max(3, int(length / spacing) + 1)
    xs, ys = [], []
    for i in range(n):
        t = -length / 2 + i * spacing
        px, py = cx + dx * t, cy + dy * t
        if not (3 <= px < w - 3 and 3 <= py < h - 3):
            continue
        xs.append(px)
        ys.append(py)
        a = amp * (0.7 + 0.6 * (rng.random() if rng is not None else 0.5))
        x0, x1 = int(px) - 4, int(px) + 5
        y0, y1 = int(py) - 4, int(py) + 5
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sig = a * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * dot_sigma ** 2))
        region = img[y0:y1, x0:x1].astype(np.float64) + sig
        img[y0:y1, x0:x1] = np.clip(region, 0, 65535).astype(img.dtype)
    if not xs:
        return None
    half_thick = max(2.0 * dot_sigma, 4.8)
    bx0, bx1 = max(0.0, min(xs) - half_thick), min(float(w), max(xs) + half_thick)
    by0, by1 = max(0.0, min(ys) - half_thick), min(float(h), max(ys) + half_thick)
    return [bx0, by0, bx1 - bx0, by1 - by0]


def render_comet(img, cx, cy, angle_deg, length, amp_head, sigma, rng=None):
    """Streak whose brightness ramps to a bright head at one end (comet/meteor poison type)."""
    h, w = img.shape
    ang = np.deg2rad(angle_deg)
    dx, dy = np.cos(ang), np.sin(ang)
    x0, y0 = cx - dx * length / 2, cy - dy * length / 2  # tail
    x1, y1 = cx + dx * length / 2, cy + dy * length / 2  # head
    pad = int(3 * sigma + 4)
    xa, xb = max(0, int(min(x0, x1)) - pad), min(w, int(max(x0, x1)) + pad + 1)
    ya, yb = max(0, int(min(y0, y1)) - pad), min(h, int(max(y0, y1)) + pad + 1)
    if xb <= xa or yb <= ya:
        return None
    yy, xx = np.mgrid[ya:yb, xa:xb]
    px, py = xx - x0, yy - y0
    seg2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
    t = np.clip((px * (x1 - x0) + py * (y1 - y0)) / (seg2 + 1e-9), 0, 1)
    d2 = (px - t * (x1 - x0)) ** 2 + (py - t * (y1 - y0)) ** 2
    tail_frac = 0.02 + 0.08 * (rng.random() if rng is not None else 0.5)
    ramp = tail_frac + (1 - tail_frac) * t ** 2.0  # steep ramp: unambiguous comet, not a smooth streak
    signal = amp_head * ramp * np.exp(-d2 / (2 * sigma ** 2))
    # bright head blob
    signal += amp_head * 1.2 * np.exp(-((xx - x1) ** 2 + (yy - y1) ** 2) / (2 * (sigma * 1.15) ** 2))
    region = img[ya:yb, xa:xb].astype(np.float64) + signal
    img[ya:yb, xa:xb] = np.clip(region, 0, 65535).astype(img.dtype)
    half_thick = max(2.0 * sigma, 4.8)
    ex = half_thick * abs(dy) + 2.0 * abs(dx)
    ey = half_thick * abs(dx) + 2.0 * abs(dy)
    bx0 = max(0.0, min(x0, x1) - ex)
    by0 = max(0.0, min(y0, y1) - ey)
    bx1 = min(float(w), max(x0, x1) + ex)
    by1 = min(float(h), max(y0, y1) + ey)
    return [bx0, by0, bx1 - bx0, by1 - by0]


def extract_poison_patches(unlearn_dir, poison_gt):
    """Background-subtracted signal patches of the 20 real poison streaks."""
    import cv2

    patches = []
    for img_id, (x, y, w, h) in poison_gt.items():
        img = cv2.imread(str(unlearn_dir / f"{img_id}.png"), cv2.IMREAD_UNCHANGED)
        m = 4
        x0, y0 = max(0, int(x - m)), max(0, int(y - m))
        x1, y1 = min(1024, int(x + w + m)), min(1024, int(y + h + m))
        crop = img[y0:y1, x0:x1].astype(np.float64)
        sig = np.clip(crop - np.median(crop), 0, None)
        # zero-out weak noise so we paste mostly streak signal
        sig[sig < 3.5 * 1.4826 * np.median(np.abs(crop - np.median(crop)))] = 0
        patches.append(sig)
    return patches


def paste_patch(img, patch, cx, cy, rng):
    """Paste a (possibly rotated/flipped) signal patch centered at (cx, cy). Returns xywh bbox."""
    p = patch
    k = int(rng.integers(0, 4))
    p = np.rot90(p, k)
    if rng.random() < 0.5:
        p = p[:, ::-1]
    ph, pw = p.shape
    h, w = img.shape
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    if x0 < 0 or y0 < 0 or x0 + pw > w or y0 + ph > h:
        return None
    region = img[y0:y0 + ph, x0:x0 + pw].astype(np.float64) + p
    img[y0:y0 + ph, x0:x0 + pw] = np.clip(region, 0, 65535).astype(img.dtype)
    return [float(x0), float(y0), float(pw), float(ph)]
