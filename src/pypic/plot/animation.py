"""Animation helpers."""

from __future__ import annotations

from functools import partial

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def make_grid_animation(x_lab, y_lab, field_stack, **kwargs):
    """Create an animation from a stack of 2D fields."""

    save_dir = kwargs.pop("save_dir", None)
    times = kwargs.pop("times", np.arange(field_stack.shape[0]))
    clim = kwargs.pop("clim", None)
    cmap = kwargs.pop("cmap", None)
    xlim = kwargs.pop("xlim", (x_lab.min(), x_lab.max()))
    ylim = kwargs.pop("ylim", (y_lab.min(), y_lab.max()))
    yscale = kwargs.pop("yscale", "linear")
    ylabel = kwargs.pop("ylabel", "Y [um]")
    xlabel = kwargs.pop("xlabel", "X [um]")
    step = kwargs.pop("step", 1) or 1
    figsize = kwargs.pop("figsize", (5, 2))
    fps = kwargs.pop("fps", 10)
    if_log_norm = kwargs.pop("if_log_norm", False)
    quantile = kwargs.pop("quantile", 0.1)

    x_mask = (x_lab >= xlim[0]) & (x_lab <= xlim[1])
    y_mask = (y_lab >= ylim[0]) & (y_lab <= ylim[1])
    initial = field_stack[0][np.ix_(y_mask, x_mask)]

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_yscale(yscale)
    if if_log_norm:
        positive = initial[initial > 0]
        vmin = np.quantile(positive, quantile) if positive.size else 1e-12
        vmax = max(float(initial.max()), vmin)
        image = ax.pcolormesh(
            x_lab[x_mask],
            y_lab[y_mask],
            initial,
            cmap=cmap,
            norm=LogNorm(vmin=max(vmin, 1e-12), vmax=vmax),
            shading="auto",
            animated=True,
        )
    else:
        image = ax.pcolormesh(
            x_lab[x_mask],
            y_lab[y_mask],
            initial,
            cmap=cmap,
            shading="auto",
            animated=True,
        )

    fig.colorbar(image, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    title = ax.set_title(f"time: {times[0]:.3f} [ps]")
    fig.tight_layout()

    def update(frame, image, *, times, field_stack, title):
        fresh = field_stack[frame][np.ix_(y_mask, x_mask)]
        image.set_array(fresh.ravel())
        if clim is not None:
            image.set_clim(*clim)
        elif if_log_norm:
            positive = fresh[fresh > 0]
            vmin = np.quantile(positive, quantile) if positive.size else 1e-12
            vmax = max(float(fresh.max()), vmin)
            image.set_clim(max(vmin, 1e-12), vmax)
        else:
            vmax = float(np.max(np.abs(fresh)))
            if np.min(fresh) < 0:
                image.set_clim(-vmax, vmax)
            else:
                image.set_clim(float(fresh.min()), float(fresh.max()))
        title.set_text(f"time: {times[frame]:.3f} [ps]")
        return (image,)

    ani = animation.FuncAnimation(
        fig,
        partial(update, image=image, times=times, field_stack=field_stack, title=title),
        frames=range(0, field_stack.shape[0], step),
        blit=True,
        interval=fps,
    )
    if save_dir is not None:
        ani.save(save_dir, fps=fps)
    return ani, fig, ax
