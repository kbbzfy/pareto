"""Non-dominated filtering and exact hypervolume (minimisation convention)."""
from __future__ import annotations

import numpy as np


def nondominated(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows; all objectives minimised. Duplicates keep one copy."""
    pts = np.asarray(points, dtype=float)
    keep = np.ones(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        if not keep[i]:
            continue
        dominated_by = np.all(pts <= p, axis=1) & np.any(pts < p, axis=1)
        duplicate_before = np.all(pts == p, axis=1) & (np.arange(len(pts)) < i)
        if dominated_by.any() or duplicate_before.any():
            keep[i] = False
    return keep


def hypervolume(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact hypervolume dominated by `points` and bounded by `ref` (minimisation)."""
    pts = np.asarray(points, dtype=float)
    ref = np.asarray(ref, dtype=float)
    pts = pts[np.all(pts < ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    pts = pts[nondominated(pts)]
    return _hv(pts, ref)


def _hv(pts: np.ndarray, ref: np.ndarray) -> float:
    if pts.shape[1] == 1:
        return float(ref[0] - pts[:, 0].min())
    if pts.shape[1] == 2:
        order = np.argsort(pts[:, 0])
        hv, best_y = 0.0, ref[1]
        for x, y in pts[order]:
            if y < best_y:
                hv += (ref[0] - x) * (best_y - y)
                best_y = y
        return float(hv)
    # slice along the last objective (HSO)
    order = np.argsort(pts[:, -1])
    pts = pts[order]
    hv = 0.0
    for i in range(len(pts)):
        upper = pts[i + 1, -1] if i + 1 < len(pts) else ref[-1]
        depth = upper - pts[i, -1]
        if depth <= 0:
            continue
        front = pts[: i + 1, :-1]
        front = front[nondominated(front)]
        hv += depth * _hv(front, ref[:-1])
    return float(hv)


def normalized_hv(objs: np.ndarray, ref: np.ndarray, ideal: np.ndarray, maximize: bool) -> float:
    """Hypervolume divided by the box between ideal and reference point, as in PMOCO/WE.

    For maximisation problems pass ref/ideal in the original (positive) units, e.g. Bi-KP50
    ref=(5, 5), ideal=(30, 30); values are negated internally.
    """
    objs, ref, ideal = (np.asarray(a, dtype=float) for a in (objs, ref, ideal))
    if maximize:
        objs, ref, ideal = -objs, -ref, -ideal
    return hypervolume(objs, ref) / float(np.prod(ref - ideal))
