"""Analyze the arrays in one Stokes, spin or vector-field snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pypic.physics import bin_spins, diagnose, diagnose_stokes
from pypic.physics.topology import REASONS, Boundary, Order


def analyze(
    data: Mapping[str, np.ndarray],
    *,
    order: Order | None = None,
    intensity: float = 0.0,
    dop: float = 0.0,
    min_norm: float = 0.0,
    min_neff: float = 1.0,
    periods: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return JSON-safe metadata and numeric maps for a single input snapshot.

    Expect x and y and one of field, stokes, spin. Particle rows require x_edges
    and y_edges. Coordinates, mask and fields must use the same spatial order.
    """
    kinds = set(data) & {"stokes", "field", "spin"}
    if len(kinds) != 1:
        raise ValueError("include exactly one of stokes, field, spin")
    kind = kinds.pop()
    required = {"x", "y"} | ({"x_edges", "y_edges"} if kind == "spin" else set())
    missing = required.difference(data.keys())
    if missing:
        raise ValueError("Missing snapshot arrays: " + ", ".join(sorted(missing)))
    boundary: Boundary = "periodic" if periods is not None else "open"
    extra: dict[str, Any] = {"kind": kind, "output_order": "yx", "reason_labels": REASONS}
    maps: dict[str, np.ndarray] = {}
    if kind != "stokes" and (intensity or dop):
        raise ValueError("intensity and dop apply only to Stokes data")
    if kind == "spin":
        if order is not None or "mask" in data:
            raise ValueError("spin denotes particle rows. Preselect rows before deposition")
        m = bin_spins(
            data["x"],
            data["y"],
            data["spin"],
            data["x_edges"],
            data["y_edges"],
            weights=data.get("weights"),
            min_neff=min_neff,
            min_polarization=min_norm,
        )
        d = diagnose(m.mean, order="yx", x=m.x, y=m.y, mask=m.valid, boundary=boundary, periods=periods)
        maps = {
            k: getattr(m, k) for k in ("n", "n_eff", "weight_sum", "mean", "polarization", "empty", "sparse", "weak")
        }
        extra.update(
            empty=int(m.empty.sum()),
            sparse=int(m.sparse.sum()),
            weak=int(m.weak.sum()),
            outside=m.n_outside,
            zero_weight=m.n_zero_weight,
        )
    else:
        if min_neff != 1.0:
            raise ValueError("min_neff applies only to particles")
        if order not in ("xy", "yx"):
            raise ValueError("Grid input requires --order yx or --order xy")
        x, y, mask = data["x"], data["y"], data.get("mask")
        if kind == "stokes":
            d = diagnose_stokes(
                data[kind],
                order=order,
                x=x,
                y=y,
                mask=mask,
                min_intensity=intensity,
                min_dop=dop,
                min_norm=min_norm,
                boundary=boundary,
                periods=periods,
            )
        else:
            d = diagnose(
                data[kind], order=order, x=x, y=y, mask=mask, min_norm=min_norm, boundary=boundary, periods=periods
            )
    maps.update({k: v for k, v in vars(d).items() if isinstance(v, np.ndarray)})
    report = dict(
        **extra,
        **d.summary(),
        input_order=order,
        min_intensity=intensity,
        min_dop=dop,
        min_norm=min_norm,
        min_neff=min_neff,
        periods=periods,
    )
    return report, maps
