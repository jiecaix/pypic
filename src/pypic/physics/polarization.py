"""Polarization and Stokes-vector helpers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.signal import hilbert

from .topology import diagnose_stokes


def calculate_ellipse_angles(
    amplitude_x: np.ndarray,
    amplitude_y: np.ndarray,
    phase_x: np.ndarray,
    phase_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ellipse angles ``psi`` and ``chi`` from field amplitudes and phases."""

    ex = np.asarray(amplitude_x) * np.exp(1j * np.asarray(phase_x))
    ey = np.asarray(amplitude_y) * np.exp(1j * np.asarray(phase_y))

    intensity = np.abs(ex) ** 2 + np.abs(ey) ** 2
    safe_intensity = np.where(intensity == 0, 1.0, intensity)
    q = np.abs(ex) ** 2 - np.abs(ey) ** 2
    u = 2 * np.real(ex * np.conj(ey))
    v = -2 * np.imag(ex * np.conj(ey))

    psi = 0.5 * np.arctan2(u, q)
    chi = 0.5 * np.arcsin(np.clip(v / safe_intensity, -1.0, 1.0))
    return psi, chi


def stokes_from_ellipse(
    psi: np.ndarray,
    chi: np.ndarray,
    units: str = "radian",
) -> np.ndarray:
    """Return normalized Stokes vectors from ellipse angles."""

    if units == "degree":
        psi_rad = np.radians(psi)
        chi_rad = np.radians(chi)
    else:
        psi_rad = np.asarray(psi)
        chi_rad = np.asarray(chi)

    s1 = np.cos(2 * psi_rad) * np.cos(2 * chi_rad)
    s2 = np.sin(2 * psi_rad) * np.cos(2 * chi_rad)
    s3 = np.sin(2 * chi_rad)
    s0 = np.ones_like(s1)
    norm = np.sqrt(s1**2 + s2**2 + s3**2)
    safe_norm = np.where(norm == 0, 1.0, norm)
    return np.array([s0, s1 / safe_norm, s2 / safe_norm, s3 / safe_norm])


def stokes_from_fields(ex: np.ndarray, ey: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Estimate Stokes vectors from time-domain electric-field components."""

    e_x = np.conj(hilbert(ex, axis=0))
    e_y = np.conj(hilbert(ey, axis=0))

    intensity = np.mean(np.real(e_x) ** 2, axis=0) + np.mean(np.real(e_y) ** 2, axis=0)
    q = np.mean(np.real(e_x) ** 2, axis=0) - np.mean(np.real(e_y) ** 2, axis=0)

    e_a = (e_x + e_y) / np.sqrt(2)
    e_b = (e_y - e_x) / np.sqrt(2)
    u = np.mean(np.real(e_a) ** 2, axis=0) - np.mean(np.real(e_b) ** 2, axis=0)

    e_r = (e_x + 1j * e_y) / np.sqrt(2)
    e_l = (e_x - 1j * e_y) / np.sqrt(2)
    v = np.mean(np.real(e_r) ** 2, axis=0) - np.mean(np.real(e_l) ** 2, axis=0)

    stokes = np.array([intensity, q, u, v])
    if normalize:
        safe_intensity = np.where(stokes[0] == 0, 1.0, stokes[0])
        stokes = stokes / safe_intensity
    return stokes


def ellipse_from_stokes(stokes_vector: np.ndarray) -> np.ndarray:
    """Recover ``psi`` and ``chi`` from a Stokes vector."""

    intensity, q, u, v = stokes_vector
    safe_intensity = np.where(intensity == 0, 1.0, intensity)
    psi = 0.5 * np.arctan2(u, q)
    chi = 0.5 * np.arcsin(np.clip(v / safe_intensity, -1.0, 1.0))
    return np.array([psi, chi])


def polarization_degree(
    intensity: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Return the degree of polarization."""

    safe_intensity = np.where(intensity == 0, 1.0, intensity)
    return np.sqrt(q**2 + u**2 + v**2) / safe_intensity


def get_skyrmion_number(
    stokes: np.ndarray,
    *,
    method: Literal["legacy", "solid", "fd"] = "legacy",
    order: Literal["yx", "xy"] = "yx",
    allow_open: bool = False,
    **kwargs: Any,
) -> float:
    """Return a scalar skyrmion number for a Stokes field.

    The one-argument call preserves the original nodal difference and (4,ny,nx)
    convention, including its treatment of zero vectors. Use method="solid"
    or "fd" for explicit physical axes, masks and polarization thresholds.
    These methods forward kwargs to diagnose_stokes and reject warnings.
    allow_open only permits a varying rim. Inspect diagnose_stokes directly
    for partial domains or unresolved samples.
    """
    if method in ("solid", "fd"):
        result = diagnose_stokes(stokes, order=order, **kwargs)
        return result.charge(method, allow_open=allow_open)
    if method != "legacy":
        raise ValueError("method must be 'legacy', 'solid' or 'fd'")
    if order != "yx" or allow_open or kwargs:
        raise ValueError("Choose method='solid' or 'fd' to use new diagnostic options")

    stokes_vectors = np.array([stokes[1], stokes[2], stokes[3]]).transpose(2, 1, 0)
    norm = np.linalg.norm(stokes_vectors, axis=2, keepdims=True)
    safe_norm = np.where(norm == 0, 1.0, norm)
    normalized = stokes_vectors / safe_norm

    d_s_dx = np.gradient(normalized, axis=0)
    d_s_dy = np.gradient(normalized, axis=1)
    cross_product = np.cross(d_s_dx, d_s_dy)
    density = np.einsum("ijk,ijk->ij", normalized, cross_product)
    return float(np.sum(density) / (4 * np.pi))


def generate_rotated_ellipse(
    center: tuple[float, float],
    radius: float,
    psi_angle: float,
    chi_angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an ellipse rotated by ``psi_angle`` with eccentricity from ``chi_angle``."""

    width = radius * np.cos(np.radians(chi_angle))
    height = radius * np.sin(np.radians(chi_angle))

    theta = np.linspace(0, -2 * np.pi, 100)
    x = center[0] + width / 2 * np.cos(theta)
    y = center[1] + height / 2 * np.sin(theta)

    angle = np.radians(psi_angle)
    rotated_x = center[0] + (x - center[0]) * np.cos(angle) - (y - center[1]) * np.sin(angle)
    rotated_y = center[1] + (x - center[0]) * np.sin(angle) + (y - center[1]) * np.cos(angle)
    return rotated_x, rotated_y


get_ellipse = calculate_ellipse_angles

__all__ = [
    "calculate_ellipse_angles",
    "ellipse_from_stokes",
    "generate_rotated_ellipse",
    "get_ellipse",
    "get_skyrmion_number",
    "polarization_degree",
    "stokes_from_ellipse",
    "stokes_from_fields",
]
