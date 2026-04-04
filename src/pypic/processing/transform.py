"""Coordinate transforms."""

from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.interpolate import RegularGridInterpolator


def affine_transform(
    z: np.ndarray,
    time: np.ndarray,
    field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a field from ``(z, t)`` coordinates into a retarded-time grid."""

    t = time[:, 0]
    tau = time - z / c
    z_left, z_right = z[0][-1], z[-1][0]
    t_start, t_end = tau.min(), tau.max()
    dt = t[1] - t[0]

    z_new = np.linspace(z_left, z_right, 1000)
    t_new = np.arange(t_start, t_end, dt)
    grid_z, grid_tau = np.meshgrid(z_new, t_new)
    xi = z - c * time

    interpolator = RegularGridInterpolator(
        (xi[0, :], time[:, 0]),
        field.T,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    grid_t = grid_tau + grid_z / c
    grid_xi = grid_z - c * grid_t
    field_new = interpolator((grid_xi, grid_t))
    return z_new, t_new, field_new


__all__ = ["affine_transform"]
