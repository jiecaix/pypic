"""Resampling helpers."""

from __future__ import annotations

import numpy as np


def downsample_nd_array(arr: np.ndarray, factor: tuple[int, ...]) -> np.ndarray:
    """Downsample an array by averaging neighboring values."""

    if len(factor) != arr.ndim:
        raise ValueError("factor must have one entry per dimension.")
    if not all(isinstance(f, int) and f > 0 for f in factor):
        raise ValueError("factor must contain positive integers.")
    if not all(size % step == 0 for size, step in zip(arr.shape, factor, strict=False)):
        raise ValueError("Each factor must evenly divide the corresponding axis length.")

    new_shape = tuple(size // step for size, step in zip(arr.shape, factor, strict=False))
    reshape_pattern = tuple(value for pair in zip(new_shape, factor, strict=False) for value in pair)
    reshaped = arr.reshape(reshape_pattern)
    reduce_axes = tuple(range(1, 2 * arr.ndim, 2))
    return reshaped.mean(axis=reduce_axes)


def reduce_array(arr: np.ndarray) -> np.ndarray:
    """Average every 2x2 block of a 2D array."""

    if arr.ndim != 2:
        raise ValueError("reduce_array expects a 2D array.")
    return downsample_nd_array(arr, (2, 2))


__all__ = ["downsample_nd_array", "reduce_array"]

