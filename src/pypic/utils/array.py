"""Generic array helpers."""

from __future__ import annotations

import numpy as np


def cell_bounds(points: np.ndarray, bound_position: float = 0.5) -> np.ndarray:
    """Calculate cell boundaries for a uniformly-spaced 1D coordinate array."""

    points = np.asarray(points)
    if points.ndim != 1:
        raise ValueError("Only 1D points are allowed.")
    diffs = np.diff(points)
    if diffs.size == 0:
        raise ValueError("At least two points are required.")
    delta = diffs[0] * bound_position
    return np.concatenate([[points[0] - delta], points + delta])


_cell_bounds = cell_bounds

__all__ = ["_cell_bounds", "cell_bounds"]
