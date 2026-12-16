"""Analytic fixtures for topology validation."""

from __future__ import annotations

import numpy as np


def grid(size, half_width=1.5):
    t = np.linspace(-half_width, half_width, size)
    return t, *np.meshgrid(t, t)


def texture(x, y, *, m=1, theta_end=np.pi, radius=1.0, gamma=0.0):
    """Polar angle increases linearly up to radius. North-pole core."""
    r = np.hypot(x, y)
    theta = theta_end * np.minimum(r / radius, 1.0)
    phi = m * np.arctan2(y, x) + gamma
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)


def as_stokes(v, intensity=1.0):
    """v is a polarization fraction vector, shape (...,3)."""
    s0 = np.broadcast_to(intensity, v.shape[:2])
    return np.concatenate([s0[None], np.moveaxis(v * s0[..., None], -1, 0)])


def domain_reference(x, y, cells, *, m=1, theta_end=np.pi, radius=1.0, degree=16):
    """Continuum Q over a union of *physical rectangles* for texture().

    Integrate m(1-cos(theta)) dphi/(4 pi) along the oriented boundary.
    Shared edges cancel, inner loops are clockwise. No spin interpolation,
    derivatives of the sampled field or spherical triangles enter this test.
    Gauss-Legendre quadrature per boundary segment. Use ascending axes.
    """
    x, y = np.asarray(x), np.asarray(y)
    if cells.shape != (len(y) - 1, len(x) - 1) or not cells.any():
        raise ValueError("expected nonempty, nonperiodic cell support")
    cells = cells.astype(np.int8)
    horizontal = np.diff(cells, axis=0, prepend=0, append=0)
    vertical = -np.diff(cells, axis=1, prepend=0, append=0)
    tau, weight = np.polynomial.legendre.leggauss(degree)
    t = (1 + tau) * 0.5
    total = 0.0
    for axis, signs in enumerate((horizontal, vertical)):
        j, i = np.nonzero(signs)
        vx, vy = x[i + 1 - axis] - x[i], y[j + axis] - y[j]
        r = np.hypot(x[i, None] + t * vx[:, None], y[j, None] + t * vy[:, None])
        # 2 sin^2(theta/2) avoids cancellation at the core
        half = 0.5 * theta_end * np.minimum(r / radius, 1.0)
        ratio = np.divide(np.sin(half), r, out=np.full_like(r, 0.5 * theta_end / radius), where=r > 0)
        total += (signs[j, i] * (x[i] * vy - y[j] * vx) * ((ratio**2) @ weight)).sum()
    return float(m * total / (4 * np.pi))
