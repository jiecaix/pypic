"""Layout helpers for colorbars and auxiliary axes."""

from __future__ import annotations

import matplotlib.pyplot as plt


def add_cax(fig: plt.Figure | plt.SubFigure, ax: plt.Axes) -> plt.Axes:
    """Add a slim colorbar axis to the right of ``ax``."""

    box = ax.get_position()
    rect = (box.x1 + 0.03 * box.width, box.y0, 0.02 * box.width, box.height)
    return fig.add_axes(rect)


def make_axes(
    fig: plt.Figure | plt.SubFigure,
    ax: plt.Axes,
    rec: tuple[float, float, float, float] = (0.05, 1.08, 0.30, 0.05),
) -> plt.Axes:
    """Add an auxiliary axes relative to ``ax``."""

    box = ax.get_position()
    rect = (box.x0 + rec[0], box.y1 + rec[1], rec[2], box.height * rec[3])
    return fig.add_axes(rect)


def make_cbar(
    fig: plt.Figure | plt.SubFigure,
    image,
    cax: plt.Axes,
    *,
    orientation: str = "horizontal",
    location: str = "top",
):
    """Create a colorbar on a pre-created axes."""

    return fig.colorbar(image, cax=cax, orientation=orientation, location=location)


__all__ = ["add_cax", "make_axes", "make_cbar"]
