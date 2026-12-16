"""Weighted spin diagnostics on a rectangular measurement plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SpinMap:
    """Beam polarization at bin centers, with separate quality masks.

    The spatial axes are ordered as ``(y, x)``. The final axis of ``mean``
    holds the three Cartesian spin components. Both ``mean`` and its modulus
    ``polarization`` are NaN in empty bins. Counts and weights there are zero.

    ``empty`` indicates no positive weight. ``sparse`` and ``weak`` flag
    occupied bins with insufficient effective count and polarization,
    respectively. They can overlap. ``valid`` excludes all three conditions.
    The three particle exclusion counters are mutually exclusive.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    mean: NDArray[np.float64]
    polarization: NDArray[np.float64]
    n: NDArray[np.intp]
    weight_sum: NDArray[np.float64]
    n_eff: NDArray[np.float64]
    empty: NDArray[np.bool_]
    sparse: NDArray[np.bool_]
    weak: NDArray[np.bool_]
    valid: NDArray[np.bool_]
    n_rejected: int
    n_zero_weight: int
    n_outside: int


def _real(values: ArrayLike, name: str) -> NDArray[np.float64]:
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    return np.asarray(values, dtype=np.float64)


def _edges(values: ArrayLike, name: str) -> NDArray[np.float64]:
    edges = _real(values, name)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or not (edges[1:] > edges[:-1]).all():
        raise ValueError(f"{name} must be a finite, strictly increasing 1D array")
    return edges


def _indices(edges: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.intp]:
    # Only particles inside the measurement window reach this step.
    index = np.searchsorted(edges, values, side="right") - 1
    index[values == edges[-1]] = len(edges) - 2
    return index


def bin_spins(
    x: ArrayLike,
    y: ArrayLike,
    spin: ArrayLike,
    x_edges: ArrayLike,
    y_edges: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    min_neff: float = 1.0,
    min_polarization: float = 0.0,
    invalid: Literal["raise", "omit"] = "raise",
) -> SpinMap:
    """Bin particle spins expressed in a common Cartesian frame.

    Select a time slice or observation plane before calling this function.
    Pass real positions of shape ``(N,)`` and dimensionless spin vectors of
    shape ``(N, 3)`` with norm at most one (rounding tolerance 1e-6). A zero
    spin with positive weight contributes to the population. Individual
    spins are averaged without normalizing them first.

    Both edge arrays must be strictly increasing. Each bin includes its
    left edge. Only the last bin includes its right edge. The optional
    ``weights`` array of shape ``(N,)`` gives nonnegative particle
    multiplicities and defaults to ones. Negative weights always raise.

    The effective count is ``sum(w)**2 / sum(w**2)``. This measures weight
    concentration without correcting for correlations. Valid bins require
    effective count >= ``min_neff`` and norm of the weighted mean
    > ``min_polarization``. Select thresholds for the measurement at hand.

    Nonfinite rows and excessive spin magnitudes raise a ValueError by
    default. With ``invalid="omit"`` these rows contribute to ``n_rejected``.
    Of the remaining rows, ``n_zero_weight`` counts zero weights and
    ``n_outside`` counts positive weights outside the measurement window.

    Return a SpinMap. For topology diagnostics, pass its ``mean`` field
    with ``order="yx"``, center coordinates ``x``, ``y`` and ``mask=valid``.
    """
    if invalid not in ("raise", "omit"):
        raise ValueError("invalid must be 'raise' or 'omit'")
    if np.ndim(min_neff) or np.iscomplexobj(min_neff) or not np.isfinite(min_neff) or min_neff < 1.0:
        raise ValueError("min_neff must be finite and >= 1")
    if (
        np.ndim(min_polarization)
        or np.iscomplexobj(min_polarization)
        or not np.isfinite(min_polarization)
        or not 0.0 <= min_polarization <= 1.0
    ):
        raise ValueError("min_polarization must be finite and in [0, 1]")

    xe, ye = _edges(x_edges, "x_edges"), _edges(y_edges, "y_edges")
    px, py, spins = _real(x, "x"), _real(y, "y"), _real(spin, "spin")
    w = np.ones(px.size) if weights is None else _real(weights, "weights")
    if px.ndim != 1 or px.shape != py.shape or px.shape != w.shape or spins.shape != (px.size, 3):
        raise ValueError("expected x, y, weights of shape (N,) and spin of shape (N, 3)")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative particle multiplicities")

    good = np.isfinite(px) & np.isfinite(py) & np.isfinite(w)
    with np.errstate(invalid="ignore", over="ignore"):
        good &= np.einsum("ij,ij->i", spins, spins) <= (1.0 + 1e-6) ** 2
    rejected = int((~good).sum())
    if rejected and invalid == "raise":
        raise ValueError(f"{rejected} nonfinite rows or spin magnitudes above unity")
    zero_weight = int((good & (w == 0)).sum())
    positive = good & (w > 0)
    inside = positive & (px >= xe[0]) & (px <= xe[-1]) & (py >= ye[0]) & (py <= ye[-1])
    outside = int(positive.sum() - inside.sum())

    nx, ny = len(xe) - 1, len(ye) - 1
    index = _indices(ye, py[inside]) * nx + _indices(xe, px[inside])
    spins, w = spins[inside], w[inside]
    count = np.bincount(index, minlength=nx * ny).reshape(ny, nx)
    empty = count == 0

    def totals(values: NDArray[np.float64]) -> NDArray[np.float64]:
        # Even with weights, NumPy returns integer counts for an empty input.
        sums = np.bincount(index, weights=values, minlength=nx * ny)
        return sums.astype(np.float64, copy=False).reshape(ny, nx)

    # Rescale per bin before squaring to handle very large or small weights.
    # Powers of two preserve simple ratios such as 1:3 at a threshold tie.
    largest = np.zeros(nx * ny)
    np.maximum.at(largest, index, w)
    exponent = np.frexp(largest)[1]
    w = np.ldexp(w, -exponent[index])
    scaled_sum = totals(w)
    with np.errstate(over="raise"):
        weight_sum = np.ldexp(scaled_sum, exponent.reshape(ny, nx))

    n_eff = np.zeros((ny, nx))
    np.divide(scaled_sum**2, totals(w**2), out=n_eff, where=~empty)
    np.minimum(n_eff, count, out=n_eff)  # Guard the Cauchy bound against roundoff.
    mean = np.full((ny, nx, 3), np.nan)
    for axis in range(3):
        np.divide(totals(w * spins[:, axis]), scaled_sum, out=mean[..., axis], where=~empty)
    polarization = np.linalg.norm(mean, axis=-1)

    # Allow last-bit differences when weight units change at a threshold tie.
    tie = np.isclose(n_eff, min_neff, rtol=32 * np.finfo(float).eps, atol=0.0)
    sparse = ~empty & (n_eff < min_neff) & ~tie
    weak = ~empty & (polarization <= min_polarization)
    return SpinMap(
        x=xe[:-1] * 0.5 + xe[1:] * 0.5,
        y=ye[:-1] * 0.5 + ye[1:] * 0.5,
        mean=mean,
        polarization=polarization,
        n=count,
        weight_sum=weight_sum,
        n_eff=n_eff,
        empty=empty,
        sparse=sparse,
        weak=weak,
        valid=~(empty | sparse | weak),
        n_rejected=rejected,
        n_zero_weight=zero_weight,
        n_outside=outside,
    )


__all__ = ["SpinMap", "bin_spins"]
