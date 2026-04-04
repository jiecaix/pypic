"""Colormap helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.pyplot import get_cmap as mpl_get_cmap


def deep_blue_white_red(colors: list[str] | None = None) -> LinearSegmentedColormap:
    """Return the project's default diverging colormap."""

    if colors is None:
        colors = ["#3B4CC0", "white", "#B40426"]
    return LinearSegmentedColormap.from_list("deep_blue_white_red", colors)


def _registered_cmap(name: str = "jet") -> LinearSegmentedColormap:
    cmap = mpl_get_cmap(name)
    values = np.linspace(0.15, 1.0, int((1.0 - 0.15) * 256))
    colors = cmap(values)
    colorlist = [(0, [1, 1, 1, 1])] + [(values[i], colors[i]) for i in range(len(values))]
    return LinearSegmentedColormap.from_list("dist", colorlist)


def _transparent_cmap(name: str, alpha: list[float]) -> LinearSegmentedColormap:
    cmap = mpl_get_cmap(name)
    values = np.linspace(0, 1, 256)
    colors = cmap(values)
    for idx, value in enumerate(alpha):
        colors[idx][3] = value
    colorlist = [(values[i], colors[i]) for i in range(256)]
    return LinearSegmentedColormap.from_list(f"{name}_transparent", colorlist)


def create_alpha(func: Callable[[int], float]) -> list[float]:
    """Create a clipped alpha ramp from a callable."""

    return [1 if func(i) > 1 else 0 if func(i) < 0 else func(i) for i in range(256)]


def get_transparent_cmap(
    name: str = "jet",
    func: Callable[[int], float] = lambda x: 0.7 + (x / 256) * 0.3,
) -> LinearSegmentedColormap:
    """Return a colormap with a programmable alpha ramp."""

    return _transparent_cmap(name, create_alpha(func))


def get_cmap(name: str = "jet") -> LinearSegmentedColormap:
    """Return the project's historical colormap variant."""

    return _registered_cmap(name)

__all__ = [
    "create_alpha",
    "deep_blue_white_red",
    "get_cmap",
    "get_transparent_cmap",
]
