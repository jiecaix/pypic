from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap
from matplotlib.pyplot import get_cmap
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def plot_lines(axs, x, y, ek, **kwargs):
    cmap = kwargs.pop("cmap", None)
    clim = kwargs.pop("clim", None)

    cur_x = x[:]
    cur_y = y[:]
    cur_dydx = ek[:]
    points = np.array([cur_x, cur_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    if clim:
        norm = plt.Normalize(*clim)
    else:
        norm = plt.Normalize(cur_dydx.min(), cur_dydx.max())
    lc = LineCollection(segments.tolist(), cmap=cmap, norm=norm)
    lc.set_array(cur_dydx)
    lc.set_linewidth(kwargs.pop("linewidth", 1.0))
    line = axs.add_collection(lc)

    return line


def plot_3d_collection(fig, points, value, cmap: Colormap | None = None):
    if cmap is None:
        cmap = get_cmap("gist_earth")

    segments = np.array([points[:-1], points[1:]]).transpose(1, 0, 2)
    ax = fig.add_subplot(111, projection="3d")
    lines = Line3DCollection(segments.tolist(), cmap=cmap, linewidths=2)
    lines.set_array(np.asarray(value))
    ax.add_collection(lines)

    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])

    return ax, lines
