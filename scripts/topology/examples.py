"""Write small, reproducible CLI fixtures. Run from the project root."""

from pathlib import Path

import numpy as np

from .particle_study import texture as spin_on_cone
from .reference import as_stokes, grid, texture


def generate(out):
    out.mkdir(exist_ok=True, parents=True)
    t, x, y = grid(65)
    r = np.hypot(x, y)
    fraction = texture(x, y) * np.where(r < 0.2, 0.01, 1.0)[..., None]
    s = as_stokes(fraction, np.exp(-(r**2) / 2))
    np.savez_compressed(out / "stokes.npz", x=t, y=t, stokes=s)
    np.savez_compressed(out / "meron.npz", x=t, y=t, field=texture(x, y, theta_end=np.pi / 2))
    rng = np.random.default_rng(32)
    size = 16384
    x, y = rng.uniform(-1.5, 1.5, (2, size))
    spin = spin_on_cone(x, y, rng.uniform(0, 2 * np.pi, size))
    w = 1.0 + 2.0 * rng.integers(2, size=size)
    e = np.linspace(-1.5, 1.5, 18)
    np.savez_compressed(out / "beam.npz", x=x, y=y, spin=spin, x_edges=e, y_edges=e, weights=w)


if __name__ == "__main__":
    generate(Path("topology-results") / "examples")
