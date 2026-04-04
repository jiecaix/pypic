"""Polarization-image helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def map_to_rgb(psi, chi, alpha):
    """Map ``psi`` and ``chi`` to RGBA values."""

    h = np.cos(psi) * np.cos(chi)
    s = np.sin(psi) * np.cos(chi)
    v = np.sin(chi)
    h = (h + 1.0) / 2.0
    s = (s + 1.0) / 2.0
    v = (v + 1.0) / 2.0
    return np.asarray([s, v, h, alpha]).transpose(1, 2, 0)


def get_example():
    """Render the canonical polarization color reference."""

    psi_range = np.linspace(-np.pi, np.pi, 500)
    chi_range = np.linspace(-np.pi / 2, np.pi / 2, 500)
    psi_grid, chi_grid = np.meshgrid(psi_range, chi_range)
    colors = map_to_rgb(psi_grid, chi_grid, np.ones_like(chi_grid))

    fig, ax = plt.subplots(figsize=(1.5, 1.5))
    image = ax.pcolormesh(np.degrees(psi_range), np.degrees(chi_range), colors, shading="auto")
    ax.set_xlabel("2$\\psi$", fontsize=10)
    ax.set_ylabel("2$\\chi$", fontsize=10)
    ax.set_title("Poincare Sphere Visualization", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, image


__all__ = ["get_example", "map_to_rgb"]
