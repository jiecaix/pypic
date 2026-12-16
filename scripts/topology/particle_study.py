"""Monte Carlo tests of binning effects on a prescribed unit-charge spin field.

Run python -m scripts.topology.particle_study from the checkout. See docs/topology.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pypic.physics import bin_spins, diagnose

SEED = 130612
TRIALS = 24
POL = 0.8
MIN_NEFF = 8
MIN_POL = 0.3
HALF_WIDTH = 1.5  # units of characteristic radius
GRIDS = (17, 33, 65)
SIZES = (16384, 65536, 262144)


def texture(x, y, beta=None):
    """Compact +1 skyrmion, or unit spins with uniform cone azimuth beta."""
    theta = np.pi * np.minimum(np.hypot(x, y), 1.0)
    phi = np.arctan2(y, x)
    st, ct = np.sin(theta), np.cos(theta)
    sp, cp = np.sin(phi), np.cos(phi)
    direction = np.stack((st * cp, st * sp, ct), axis=-1)
    if beta is None:
        return direction
    # Cosine and sine components along local theta and phi basis vectors.
    a, b = np.cos(beta), np.sin(beta)
    perp = np.stack((a * ct * cp - b * sp, a * ct * sp + b * cp, -a * st), axis=-1)
    return POL * direction + np.sqrt(1 - POL**2) * perp


def trials(seed, count):
    grids = {}
    for nb in GRIDS:
        edges = np.linspace(-HALF_WIDTH, HALF_WIDTH, nb + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        truth = texture(*np.meshgrid(centers, centers))
        full = diagnose(truth, x=centers, y=centers, order="yx")
        grids[nb] = (edges, truth, full)

    for rep in range(count):
        # Trials are independent. Conditions within a trial share particles.
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        x, y = rng.uniform(-HALF_WIDTH, HALF_WIDTH, (2, max(SIZES)))
        spin = texture(x, y, rng.uniform(0, 2 * np.pi, max(SIZES)))
        weight = 1.0 + 2.0 * rng.integers(2, size=max(SIZES))
        for size in SIZES:
            for nb, (edges, truth, full) in grids.items():
                for group, w in (("equal", None), ("mixed", weight[:size])):
                    m = bin_spins(
                        x[:size],
                        y[:size],
                        spin[:size],
                        edges,
                        edges,
                        weights=w,
                        min_neff=MIN_NEFF,
                        min_polarization=MIN_POL,
                    )
                    d = diagnose(m.mean, order="yx", x=m.x, y=m.y, mask=m.valid)
                    # Compare only the same cells. A geometric exclusion not
                    # due to the vertex mask is not a matched observation.
                    ref = full if m.valid.all() else diagnose(truth, order="yx", x=m.x, y=m.y, mask=m.valid)
                    same = np.array_equal(d.usable, ref.usable)
                    yield dict(
                        seed=seed,
                        rep=rep,
                        particles=size,
                        bins=nb,
                        weights=group,
                        pol=POL,
                        min_neff=MIN_NEFF,
                        min_pol=MIN_POL,
                        half_width=HALF_WIDTH,
                        mean_neff=m.n_eff.mean(),
                        empty=m.empty.mean(),
                        sparse=m.sparse.mean(),
                        weak=m.weak.mean(),
                        valid=m.valid.mean(),
                        coverage=d.coverage,
                        available=int(np.isfinite(d.q_solid)),
                        complete=int(d.complete),
                        q_solid=d.q_solid,
                        q_fd=d.q_fd,
                        q_ref_solid=ref.q_solid if same else np.nan,
                        q_ref_fd=ref.q_fd if same else np.nan,
                        q_full_solid=full.q_solid,
                        q_full_fd=full.q_fd,
                        diagonal_l1=d.diagonal_l1,
                        max_edge_deg=d.max_edge_deg,
                        flags="|".join(d.flags),
                    )


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["particles"], row["bins"], row["weights"])
        groups.setdefault(key, []).append(row)
    for (size, nb, group), records in groups.items():

        def get(key, records=records):
            return np.asarray([r[key] for r in records])

        def mean(a):
            a = a[np.isfinite(a)]
            return float(np.mean(a)) if a.size else np.nan

        def sd(a):
            a = a[np.isfinite(a)]
            return float(np.std(a, ddof=1)) if a.size > 1 else np.nan

        complete = get("complete").astype(bool)
        total = dict(
            seed=records[0]["seed"],
            particles=size,
            bins=nb,
            weights=group,
            trials=len(records),
            mean_count=size / nb**2,
            mean_neff=mean(get("mean_neff")),
            mean_valid=mean(get("valid")),
            mean_coverage=mean(get("coverage")),
            available_rate=mean(get("available")),
            complete_rate=mean(get("complete")),
            diagonal_l1_mean=mean(get("diagonal_l1")),
            max_edge_deg_mean=mean(get("max_edge_deg")),
        )
        for method in ("solid", "fd"):
            q = get("q_" + method)
            ref = get("q_ref_" + method)
            delta = q - ref
            # Open-domain Q has no full-domain +1 target. Only compute bias
            # to +1 if the full grid was observed, and label this conditional.
            total.update(
                {
                    method + "_observed_mean": mean(q),
                    method + "_observed_sd": sd(q),
                    method + "_matched_n": int(np.isfinite(delta).sum()),
                    method + "_matched_bias": mean(delta),
                    method + "_matched_rmse": np.sqrt(mean(delta**2)),
                    method + "_complete_n": int(np.isfinite(q[complete]).sum()),
                    method + "_complete_bias": mean(q[complete] - 1.0),
                    method + "_complete_sd": sd(q[complete]),
                    method + "_grid_reference": records[0]["q_full_" + method],
                }
            )
        yield total


def write_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--output", type=Path, default=Path("topology-results"))
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("require trials >= 1, seed >= 0")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(trials(args.seed, args.trials))
    write_csv(args.output / "particle_trials.csv", rows)
    write_csv(args.output / "particles.csv", list(summarize(rows)))
    print(f"Particle study: {len(rows)} observations in {args.output}")


if __name__ == "__main__":
    main()
