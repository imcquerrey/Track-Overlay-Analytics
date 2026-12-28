"""Projection mathematics for the virtual splits."""

import numpy as np


def _project_point_to_polyline_windowed_m(p_m, poly_m, seg_hint=None, window=120):
    """Project p_m (meters) onto polyline poly_m (Nx2 meters).
    If seg_hint is provided, restrict search to +-window segments around seg_hint (circular).
    Returns (proj_xy, seg_idx, t) where seg_idx is 0..n-2 and t is [0..1] within that segment.
    """
    p = np.asarray(p_m, dtype=np.float64)
    pts = np.asarray(poly_m, dtype=np.float64)
    n = int(len(pts))
    if n < 2:
        return (pts[0] if n == 1 else p), 0, 0.0

    seg_n = n - 1
    if seg_hint is None:
        cand = np.arange(seg_n, dtype=np.int32)
    else:
        w = int(max(5, window))
        deltas = np.arange(-w, w + 1, dtype=np.int32)
        cand = (int(seg_hint) + deltas) % seg_n

    a = pts[cand]
    b = pts[cand + 1]
    ab = b - a
    ap = p - a
    ab_len2 = np.sum(ab * ab, axis=1) + 1e-12
    t = np.clip(np.sum(ap * ab, axis=1) / ab_len2, 0.0, 1.0)
    proj = a + (ab * t[:, None])
    d2 = np.sum((proj - p) ** 2, axis=1)
    k = int(np.argmin(d2))
    seg_idx = int(cand[k])
    return proj[k], seg_idx, float(t[k])


def _unwrap_near(x, ref):
    """Return x (possibly +/-1) that is closest to ref."""
    cands = (x, x + 1.0, x - 1.0)
    return min(cands, key=lambda v: abs(v - ref))


def _project_point_to_polyline_m(p_m, poly_m):
    # Returns closest point on polyline to p_m (both in meters), and its index.
    p = np.asarray(p_m, dtype=np.float64)
    pts = np.asarray(poly_m, dtype=np.float64)
    if len(pts) < 2:
        return pts[0] if len(pts) == 1 else p, 0

    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    ap = p - a
    ab_len2 = np.sum(ab * ab, axis=1) + 1e-12
    t = np.clip(np.sum(ap * ab, axis=1) / ab_len2, 0.0, 1.0)
    proj = a + (ab * t[:, None])
    d2 = np.sum((proj - p) ** 2, axis=1)
    i = int(np.argmin(d2))
    return proj[i], i
