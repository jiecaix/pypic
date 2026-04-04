from __future__ import annotations

import os

import pytest

if os.environ.get("RUN_PYPIC_PLOT_TESTS") != "1":
    pytest.skip(
        "Plot tests are opt-in because Matplotlib font-cache initialization is expensive on first run.",
        allow_module_level=True,
    )

import matplotlib.pyplot as plt
import numpy as np

from pypic.plot import get_transparent_cmap, plot_lines, plot_poincare_sphere


def test_plot_lines_returns_collection():
    x = np.linspace(0, 1, 8)
    y = x**2
    values = np.linspace(0, 1, x.size - 1)
    fig, ax = plt.subplots()
    collection = plot_lines(ax, x, y, values)
    assert collection.axes is ax
    plt.close(fig)


def test_plot_poincare_sphere_returns_3d_axes():
    fig, ax = plot_poincare_sphere([(1.0, 0.0, 0.0)], labels=["Horizontal"])
    assert ax.name == "3d"
    plt.close(fig)


def test_get_transparent_cmap_returns_colormap():
    cmap = get_transparent_cmap()
    assert cmap.N == 256
