"""Reproducible deterministic and Monte Carlo topology benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from pypic.physics import diagnose, diagnose_stokes, get_skyrmion_number, loop_metrics

from .reference import as_stokes, domain_reference, grid, texture

SIZES = (33, 65, 129, 257, 513)
SEED = 20261213
SIGMAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6)
REPEATS = 40


def write(out, name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def record(name, s, d, ref=np.nan, domain=np.nan, **extra):
    old = get_skyrmion_number(s)
    return dict(
        case=name,
        ny=len(d.y),
        nx=len(d.x),
        target=ref,
        matched_domain=domain,
        legacy=old,
        fd=d.q_fd,
        solid=d.q_solid,
        other=d.q_other,
        legacy_minus_target=old - ref,
        solid_minus_target=d.q_solid - ref,
        fd_minus_domain=d.q_fd - domain,
        solid_minus_domain=d.q_solid - domain,
        coverage=d.coverage,
        valid_nodes=int((d.reason == 0).sum()),
        complete=d.complete,
        rim_deg=d.rim_max_deg,
        rim_max_abs_z=d.rim_abs_z_max,
        rim_winding=d.rim_winding,
        max_edge_deg=d.max_edge_deg,
        ambiguous=int(d.ambiguous.sum()),
        diagonal_l1=d.diagonal_l1,
        flags="|".join(d.flags),
        **extra,
    )


def clean_study(out):
    rows = []
    for size in SIZES:
        axis, x, y = grid(size)
        radius = np.hypot(x, y)
        for key, m, end in (
            ("skyrmion", 1, np.pi),
            ("opposite", -1, np.pi),
            ("meron", 1, np.pi / 2),
            ("antimeron", -1, np.pi / 2),
            ("tilted", 1, 2 * np.pi / 3),
            ("trivial", 0, np.pi),
        ):
            s = as_stokes(texture(x, y, m=m, theta_end=end))
            d = diagnose_stokes(s, x=axis, y=axis, order="yx")
            target = m * (1 - np.cos(end)) / 2
            rows.append(record(key, s, d, target, target))
        for cut in (0.0, 0.1, 0.2, 0.4):
            # cut=0 removes a single node. It has zero continuum measure.
            s = as_stokes(texture(x, y))
            s[1:, radius < cut if cut else radius == 0] = 0
            d = diagnose_stokes(s, x=axis, y=axis, order="yx")
            target = 0.5 * (1 + np.cos(np.pi * cut))
            exact = domain_reference(axis, axis, d.usable)
            rows.append(record(f"hole_{cut:g}", s, d, target, exact))
    write(out, "convergence", rows)
    for key in ("skyrmion", "meron", "hole_0.2"):
        sub = [r for r in rows if r["case"] == key]
        print(
            key,
            "legacy, FD, solid, domain:",
            *[f"{sub[-1][k]:.9f}" for k in ("legacy", "fd", "solid", "matched_domain")],
        )


def boundary_study(out):
    rows = []
    # Keep spacing fixed when cropping a 601-square image, h=0.005R.
    for width in (0.3, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5):
        axis, x, y = grid(round(width * 400) + 1, width)
        s = as_stokes(texture(x, y))
        d = diagnose_stokes(s, order="yx", x=axis, y=axis)
        ref = domain_reference(axis, axis, d.usable)
        check = domain_reference(axis, axis, d.usable, degree=32)
        rows.append(record("square", s, d, ref, ref, half_width=width, quadrature_delta=abs(ref - check)))
    write(out, "crop", rows)
    t = np.linspace(-1.5, 1.5, 96, endpoint=False)
    x, y = np.meshgrid(t, t)
    u = (x + 1.43 + 1.5) % 3.0 - 1.5
    s = as_stokes(texture(u, y))
    rows = []
    for boundary, periods, ref in (("open", None, np.nan), ("periodic", (3.0, 3.0), 1.0)):
        d = diagnose_stokes(s, order="yx", x=t, y=t, boundary=boundary, periods=periods)
        rows.append(record(boundary, s, d, ref, ref))
    write(out, "seam", rows)


def stress_study(out):
    rows = []
    xt = np.linspace(-1.5, 1.5, 81)
    yt = np.linspace(-1.3, 1.3, 67)
    x, y = np.meshgrid(xt, yt)
    n = texture(x, y)
    s = as_stokes(n)
    for name, field, order, ax, ay, target in (
        ("yx", s, "yx", xt, yt, 1),
        ("xy", s.transpose(0, 2, 1), "xy", xt, yt, 1),
        ("x_desc", s[:, :, ::-1], "yx", xt[::-1], yt, 1),
        ("x_mirror", s[:, :, ::-1], "yx", xt, yt, -1),
        ("V_flip", as_stokes(n * [1, 1, -1]), "yx", xt, yt, -1),
        ("two_flips", as_stokes(n[:, ::-1] * [1, 1, -1]), "yx", xt, yt, 1),
        ("active_rotation", as_stokes(n[..., [1, 2, 0]]), "yx", xt, yt, 1),
    ):
        d = diagnose_stokes(field, order=order, x=ax, y=ay)
        rows.append(record(name, field, d, target, target))
    write(out, "orientation", rows)
    axis, x, y = grid(129)
    n = texture(x, y)
    r = np.hypot(x, y)
    rows = []

    def add(name, s, **opts):
        d = diagnose_stokes(s, order="yx", x=axis, y=axis, **opts)
        rows.append(record(name, s, d, **{f"n_{k}": v for k, v in d.summary()["node_counts"].items()}))

    weak = r < 0.2
    add("dark_S0", as_stokes(n, (~weak).astype(float)))
    add("depolarized", as_stokes(n * (~weak)[..., None]))
    add("low_intensity", as_stokes(n, np.where(weak, 1.0e-6, 1.0)), min_intensity=0.001)
    add("low_dop", as_stokes(n * np.where(weak, 0.01, 1.0)[..., None]), min_dop=0.1)
    add("pole_not_singular", as_stokes(n))
    # An isolated in-plane vortex cannot have a continuous value at its center.
    planar = np.stack([x, y, np.zeros_like(x)], axis=-1) / 3
    add("vortex_no_limit", as_stokes(planar))
    add("one_zero", as_stokes(n * (r > 0)[..., None]))
    # Same observed outside, opposite core: distinct continuous completions.
    t = np.where(weak, np.pi - 4 * np.pi * r, np.pi * np.minimum(1.0, r))
    phi = np.arctan2(y, x)
    flipped = np.stack([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)], axis=-1)
    add("core_north", as_stokes(n))
    add("core_south", as_stokes(flipped))
    add("north_hidden", as_stokes(n), mask=~weak)
    add("south_hidden", as_stokes(flipped), mask=~weak)
    write(out, "defects", rows)
    phi = np.arange(128) * 2 * np.pi / 128
    loops = []
    for scale in [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]:
        xx, yy = scale * np.cos(phi), scale * np.sin(phi)
        pole = texture(xx, yy)
        for name, v in (
            ("regular_pole", pole),
            ("zero_with_limit", scale * pole),
            ("planar_vortex", np.stack([xx, yy, 0 * xx], -1)),
        ):
            loops.append(dict(case=name, radius=scale, **loop_metrics(v)))
    write(out, "loops", loops)
    rng = np.random.default_rng(SEED)
    v = rng.standard_normal(n.shape)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    noisy = n.copy()
    noisy[weak] = 0.01 * v[weak]
    s = as_stokes(noisy)
    rows = []
    for cut in [0.0, 0.005, 0.02, 0.05, 0.2, 0.8]:
        d = diagnose_stokes(s, order="yx", x=axis, y=axis, min_dop=cut)
        ref = domain_reference(axis, axis, d.usable)
        rows.append(record("random_weak_core", s, d, domain=ref, min_dop=cut))
    write(out, "low_dop", rows)
    rows = []
    for size in (16, 32, 64, 128, 256):
        t, x, y = grid(size)
        s = as_stokes(texture(x, y, radius=0.06))
        d = diagnose_stokes(s, order="yx", x=t, y=t)
        rows.append(record("subgrid", s, d, 1.0, 1.0))
    write(out, "alias", rows)


def noise_study(out):
    t, x, y = grid(65)
    n = texture(x, y)
    summary, rows = [], []
    for sigma in SIGMAS:
        for pin in (False, True):
            group = []
            for rep in range(REPEATS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, rep, 1]))
                v = n + sigma * rng.standard_normal(n.shape)
                if pin:
                    v[[0, -1], :] = n[[0, -1], :]
                    v[:, [0, -1]] = n[:, [0, -1]]
                d = diagnose(v, order="yx", x=t, y=t)
                q = d.q_solid
                group.append(
                    dict(
                        sigma=sigma,
                        pinned=pin,
                        rep=rep,
                        seed=SEED,
                        legacy=get_skyrmion_number(as_stokes(v)),
                        solid=q,
                        fd=d.q_fd,
                        other=d.q_other,
                        complete=d.complete,
                        diagonal_l1=d.diagonal_l1,
                        max_edge_deg=d.max_edge_deg,
                        conflict=int(d.diagonal_l1 > 0.5),
                        near_integer=int(abs(q - round(q)) < 1e-8),
                        far_from_clean=int(abs(q - 1.0) > 0.25),
                        flags="|".join(d.flags),
                    )
                )
            rows.extend(group)
            row = dict(sigma=sigma, pinned=pin, trials=len(group))
            for k in (
                "legacy",
                "fd",
                "solid",
                "other",
                "diagonal_l1",
                "max_edge_deg",
                "conflict",
                "near_integer",
                "far_from_clean",
            ):
                values = np.array([r[k] for r in group])
                row[k + "_mean"] = float(values.mean())
                row[k + "_sd"] = float(values.std(ddof=1))
            summary.append(row)
    write(out, "noise_trials", rows)
    write(out, "noise", summary)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    clean_study(out)
    boundary_study(out)
    stress_study(out)
    noise_study(out)
    meta = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        seed=SEED,
        trials=REPEATS,
        sigma=SIGMAS,
        sizes=SIZES,
        machine=platform.machine(),
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Tables written to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("topology-results"))
    run(parser.parse_args().output)
