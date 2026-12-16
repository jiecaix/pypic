"""Rebuild the report figures from CSV tables. Matplotlib is optional."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

from pypic.physics import bin_spins, diagnose

from .particle_study import SEED, SIZES
from .particle_study import texture as cone
from .reference import grid, texture

OUT = Path("topology-results")
NAVY, BLUE, TEAL, RED, GRAY = "#102f46", "#3864ad", "#007e79", "#cf502e", "#597386"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": "#b5c4cd",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.titlepad": 10,
        "grid.color": "#dfebee",
        "axes.axisbelow": True,
    }
)


def table(file, **filters):
    with (OUT / (file + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=225, facecolor="white")
    plt.close(fig)


def atlas():
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.63))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.07, wspace=0.09)
    cm = LinearSegmentedColormap.from_list("pole", ["#3768a3", "#cce3ef", "#fbf8ee", "#ffcc80", "#c14527"])
    t, x, y = grid(161)
    for i, (name, ax) in enumerate(
        zip(["Skyrmion   +1", "Meron   +1/2", "Crop   +0.5074", "Hole   0.2 R"], axes, strict=True)
    ):
        v = texture(x, y, theta_end=np.pi / 2 if i == 1 else np.pi)
        ax.imshow(v[..., 2], extent=[-1.5, 1.5, -1.5, 1.5], origin="lower", cmap=cm, vmin=-1, vmax=1)
        sl = np.s_[5::10, 5::10]
        ax.quiver(
            x[sl],
            y[sl],
            v[..., 0][sl],
            v[..., 1][sl],
            color="#15354f",
            pivot="mid",
            scale_units="xy",
            scale=6.4,
            width=0.006,
        )
        if i == 2:
            for a, b, w, h in [
                (-1.5, -1.5, 1.05, 3),
                (0.45, -1.5, 1.05, 3),
                (-0.45, 0.45, 0.9, 1.05),
                (-0.45, -1.5, 0.9, 1.05),
            ]:
                ax.add_patch(Rectangle((a, b), w, h, color="white", alpha=0.7, zorder=4, lw=0))
            ax.add_patch(Rectangle((-0.45, -0.45), 0.9, 0.9, ec=NAVY, fc="none", lw=1.6, zorder=5))
        if i == 3:
            ax.add_patch(Circle((0, 0), 0.2, edgecolor=NAVY, facecolor="white", hatch="///", zorder=5))
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5))
        ax.axis("off")
        ax.set_title(name)
    save(fig, "atlas")


def panels(width=9.4, height=3.28):
    fig, (a, b) = plt.subplots(1, 2, figsize=(width, height))
    fig.subplots_adjust(left=0.084, right=0.973, bottom=0.184, top=0.85, wspace=0.32)
    for ax in (a, b):
        ax.grid(axis="y")
    return fig, a, b


def convergence():
    fig, a, b = panels()
    for ax, title in zip((a, b), ("A   Full field  /  legacy FD", "B   Hole  /  error on retained cells"), strict=True):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Absolute error")
        ax.set_xlabel("Grid intervals per axis")
        ax.set_xticks([32, 64, 128, 256, 512], labels=["32", "64", "128", "256", "512"])
    for case, label, clr, sym in [("skyrmion", "Skyrmion", BLUE, "o"), ("meron", "Meron", TEAL, "s")]:
        r = table("convergence", case=case)
        n = col(r, "ny") - 1
        a.plot(n, abs(col(r, "legacy_minus_target")), sym + "-", color=clr, label=label)
    r = table("convergence", case="hole_0.2")
    b.plot(n, abs(col(r, "fd_minus_domain")), "o-", color=BLUE, label="Cell FD")
    b.plot(n, abs(col(r, "solid_minus_domain")), "s-", color=RED, label="Solid angle")
    for ax in (a, b):
        ax.legend(loc="lower left", borderaxespad=0.1)
    save(fig, "errors")


def core():
    fig, a, b = panels()
    r = np.linspace(0, 1, 501)
    a.set_title("A   Two possible cores", loc="left")
    a.axvspan(0, 0.2, color="#f7e4dc")
    a.plot(r, np.cos(np.pi * r), lw=2.6, color=BLUE, label="North core, Q = 1")
    a.plot(
        r,
        np.cos(np.where(r < 0.2, np.pi - 4 * np.pi * r, np.pi * r)),
        lw=2,
        ls="--",
        color=RED,
        label="South core, Q = 0",
    )
    a.set(xlabel="Radius  r / R", ylabel=r"$n_z$", xlim=(0, 1), ylim=(-1.1, 1.1))
    a.legend(loc="upper right")
    b.set_title("B   Same exterior, different domains", loc="left")
    u = table("convergence", case="hole_0.2")
    n = col(u, "nx") - 1
    b.axhline((1 + np.cos(0.2 * np.pi)) / 2, lw=1.3, ls="--", c=GRAY, label="Circular annulus")
    b.plot(n, col(u, "matched_domain"), "o-", lw=2.3, color=BLUE, label="Retained cells")
    b.plot(n, col(u, "solid"), "x", ms=8, mew=1.6, color=RED, label="Solid angle")
    b.set(ylim=(0.83, 0.915), ylabel="Integrated Q", xlabel="Grid intervals per axis")
    b.set_xscale("log", base=2)
    b.set_xticks(n, labels=n.astype(int))
    b.legend(loc="lower right")
    save(fig, "core")


def noise():
    fig, a, b = panels()
    a.set_title("A   Boundary allowed to fluctuate", loc="left")
    u = table("noise", pinned=False)[:-1]
    s = col(u, "sigma")
    for q, label, clr, mark in [("legacy", "Legacy FD", BLUE, "o"), ("solid", "Solid angle", TEAL, "s")]:
        a.errorbar(s, col(u, q + "_mean"), yerr=col(u, q + "_sd"), color=clr, marker=mark, capsize=3.5, label=label)
    a.legend(loc="upper left", ncol=2, fontsize=8.5, handlelength=1.3, columnspacing=1)
    a.set(xlabel=r"Noise per component  $\sigma$", ylabel="Mean Q  (1 SD)", ylim=(0.35, 1.8))
    b.set_title("B   Boundary fixed", loc="left")
    u = table("noise", pinned=True)
    z = np.arange(len(u))
    b.bar(z - 0.16, col(u, "conflict_mean") * 100, width=0.32, color=RED, label="Split conflict")
    b.bar(z + 0.16, col(u, "far_from_clean_mean") * 100, width=0.32, color=BLUE, label=r"$|Q-1|>0.25$")
    b.set_xticks(z, ["0", ".05", ".1", ".2", ".3", ".4", ".6"])
    b.set(xlabel=r"Noise per component  $\sigma$", ylabel="Trials (%)", ylim=(0, 110))
    b.legend(loc="upper left")
    save(fig, "noise")


def sampling():
    fig, axs = plt.subplots(1, 3, figsize=(9.4, 2.95))
    fig.subplots_adjust(left=0.015, right=0.983, bottom=0.105, top=0.835, wspace=0.08)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 0]))
    x, y = rng.uniform(-1.5, 1.5, (2, max(SIZES)))
    spin = cone(x, y, rng.uniform(0, 2 * np.pi, max(SIZES)))
    w = 1.0 + 2.0 * rng.integers(2, size=max(SIZES))
    for ax, (k, nb) in zip(axs, [(65536, 33), (65536, 65), (262144, 65)], strict=True):
        edges = np.linspace(-1.5, 1.5, nb + 1)
        m = bin_spins(x[:k], y[:k], spin[:k], edges, edges, weights=w[:k], min_neff=8, min_polarization=0.3)
        d = diagnose(m.mean, order="yx", mask=m.valid)
        cm = LinearSegmentedColormap.from_list("support", ["#eff6f6", TEAL, NAVY])
        cm.set_bad("#e88251")
        ax.imshow(
            np.ma.masked_where(~d.usable, d.solid * nb**2 / 9),
            cmap=cm,
            vmin=-0.1,
            vmax=0.94,
            interpolation="nearest",
            origin="lower",
            extent=[-1.5, 1.5, -1.5, 1.5],
        )
        ax.set_title(f"{k:,}   /   {nb} × {nb}")
        ax.axis("off")
        ax.text(0.5, -0.12, f"coverage  {d.coverage:.1%}", ha="center", transform=ax.transAxes)
    save(fig, "sampling")


if __name__ == "__main__":
    atlas()
    convergence()
    core()
    noise()
    sampling()
