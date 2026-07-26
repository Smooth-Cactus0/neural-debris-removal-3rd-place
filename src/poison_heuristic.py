"""Poison-likeness heuristic v2 (analysis only).

Improvements over v1 (which mislabeled low/mid-SNR smooth streaks as dotted):
- axis estimated from intensity^2-weighted moments over ALL pixels (not a 97th-pct subset)
- profile = per-bin max over pixels within a +/-4 px band around the axis
- noise-aware on/off threshold; profile trimmed to the streak's own extent
- `definitely_real(diag)`: diag >= 80 px cannot be poison (GT poison diag max is 70.1)
"""
import numpy as np


def poison_likeness(img, box):
    """Returns (gap_frac, slope, diag) for a detection box on a 16-bit image."""
    x, y, w, h = box
    diag = float(np.hypot(w, h))
    x0, y0 = int(max(0, x - 4)), int(max(0, y - 4))
    x1, y1 = int(min(img.shape[1], x + w + 4)), int(min(img.shape[0], y + h + 4))
    crop = img[y0:y1, x0:x1].astype(np.float64)
    if crop.size < 25:
        return 0.0, 0.0, diag
    bg = np.median(crop)
    c = crop - bg
    sigma_noise = 1.4826 * np.median(np.abs(c)) + 1e-9
    cpos = np.clip(c, 0, None)

    ww = cpos ** 2
    tot = ww.sum()
    if tot <= 0:
        return 0.0, 0.0, diag
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    xm, ym = (xx * ww).sum() / tot, (yy * ww).sum() / tot
    cxx = ((xx - xm) ** 2 * ww).sum() / tot
    cyy = ((yy - ym) ** 2 * ww).sum() / tot
    cxy = ((xx - xm) * (yy - ym) * ww).sum() / tot
    cov = np.array([[cxx, cxy], [cxy, cyy]])
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, -1]

    t = (xx - xm) * major[0] + (yy - ym) * major[1]
    d = -(xx - xm) * major[1] + (yy - ym) * major[0]
    band = np.abs(d) <= 4.0
    tb, cb = t[band], cpos[band]
    if tb.size < 10:
        return 0.0, 0.0, diag

    bin_w = 2.0
    nbin = max(6, int((tb.max() - tb.min()) / bin_w))
    edges = np.linspace(tb.min(), tb.max() + 1e-6, nbin + 1)
    idx = np.clip(np.digitize(tb, edges) - 1, 0, nbin - 1)
    prof = np.zeros(nbin)
    np.maximum.at(prof, idx, cb)

    pmax = np.percentile(prof, 90)
    on_thr = max(3.5 * sigma_noise, 0.30 * pmax)
    on = prof >= on_thr
    if on.sum() < 3:
        return 0.0, 0.0, diag
    i0, i1 = np.argmax(on), nbin - 1 - np.argmax(on[::-1])
    core = prof[i0:i1 + 1]
    if len(core) < 4:
        return 0.0, 0.0, diag
    gap_frac = float((core < on_thr).mean())
    xn = np.linspace(-0.5, 0.5, len(core))
    denom = max(np.percentile(core, 80), 1e-9)
    slope = float(np.polyfit(xn, np.clip(core / denom, 0, 2), 1)[0])
    return gap_frac, slope, diag


def classify(gap_frac, slope, diag):
    if diag >= 80:
        return "long-real"
    if gap_frac > 0.22:
        return "dotted"
    if abs(slope) > 0.6:
        return "comet"
    if diag < 80:
        return "short-smooth"
    return "long-smooth"


def definitely_real(diag):
    return diag >= 80
