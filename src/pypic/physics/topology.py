"""Oriented, masked Skyrmion diagnostics on rectilinear 2D grids.

All returned maps use [y, x] with physical axes ascending. Contributions are
integrals per cell. Missing cells are NaN, never zero. Only NumPy is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

type Order = Literal["yx", "xy"]
type Boundary = Literal["open", "periodic"]
type Method = Literal["solid", "fd"]


class NodeStatus(IntEnum):
    """First exclusion reason per input node, stored in Diagnostic.reason."""

    VALID = 0
    MASKED = 1
    NONFINITE = 2
    NO_SIGNAL = 3
    WEAK_INTENSITY = 4
    ZERO_VECTOR = 5
    WEAK_VECTOR = 6
    LOW_DOP = 7
    UNPHYSICAL_STOKES = 8


REASONS = tuple(reason.name.lower() for reason in NodeStatus)


@dataclass(frozen=True)
class Diagnostic:
    """Oriented integrals and their common support, in ascending physical y,x.

    For each usable cell, solid and other integrate the two CCW triangulations,
    fd uses centered differences. Divide each contribution by cell_area for
    a density. The reason map uses NodeStatus codes and has one entry per node.
    A complete grid alone does not imply a quantized result.
    """

    q_solid: float
    q_other: float
    q_fd: float
    diagonal_l1: float
    max_edge_deg: float
    coverage: float
    complete: bool
    boundary: str
    rim_max_deg: float
    rim_abs_z_max: float
    rim_winding: float
    flags: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    reason: np.ndarray
    cell_area: np.ndarray
    usable: np.ndarray
    ambiguous: np.ndarray
    solid: np.ndarray
    other: np.ndarray
    fd: np.ndarray

    def charge(self, method: Method = "solid", *, allow_open: bool = False) -> float:
        """Return one value only when no unresolved warnings remain.

        allow_open permits a varying rim, including a resolved Meron boundary.
        Flags for holes, degenerate triangles and large rotations still apply.
        """
        if method not in ("solid", "fd"):
            raise ValueError("method must be 'solid' or 'fd'")
        problems = set(self.flags)
        if allow_open:
            problems.discard("nonconstant_rim")
        if problems:
            raise ValueError(f"Inspect the full diagnostic before using Q: {sorted(problems)}")
        return self.q_solid if method == "solid" else self.q_fd

    def summary(self) -> dict[str, Any]:
        """Small JSON-safe report. Complete means full support, not protection."""
        data: dict[str, Any] = {
            k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in vars(self).items()
            if not isinstance(v, np.ndarray)
        }
        data["node_counts"] = {
            name: int(n)
            for name, n in zip(REASONS, np.bincount(self.reason.ravel(), minlength=len(REASONS)), strict=True)
        }
        data["ambiguous_cells"] = int(self.ambiguous.sum())
        data["usable_cells"] = int(self.usable.sum())
        data["total_cells"] = int(self.usable.size)
        data["split_conflicts"] = int((np.abs(self.solid - self.other) > 0.5).sum())
        return data


def _real(data: ArrayLike, name: str) -> np.ndarray:
    if np.iscomplexobj(data):
        raise ValueError(f"{name} must be real")
    return np.asarray(data, dtype=float)


def _cut(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _axis(data: ArrayLike | None, length: int, name: str) -> tuple[np.ndarray, slice]:
    a = np.arange(length, dtype=float) if data is None else _real(data, name)
    if length < 2 or a.shape != (length,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 1D axis of length {length} >= 2")
    if np.all(np.diff(a) > 0):
        return a, slice(None)
    if np.all(np.diff(a) < 0):
        return a[::-1], slice(None, None, -1)
    raise ValueError(f"{name} must be strictly monotone")


def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", u, v)


def _triangle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, ab: np.ndarray, bc: np.ndarray, ca: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    t = _dot(a, np.cross(b, c))
    d = 1.0 + ab + bc + ca
    # atan2 on the negative real axis has two inequivalent continuations.
    cut = (np.abs(t) <= tol) & (d <= tol)
    return np.arctan2(t, d) / (2 * np.pi), cut


def _winding(ring: np.ndarray, tol: float) -> float:
    z = ring[:, 0] + 1j * ring[:, 1]
    if (np.abs(z) <= tol).any():
        return float("nan")
    increments = np.angle(np.roll(z, -1) * z.conj())
    if np.any(np.pi - np.abs(increments) <= tol):
        return float("nan")
    return float(increments.sum() / (2 * np.pi))


def _rim(n: np.ndarray, valid: np.ndarray, tol: float) -> tuple[float, float, float]:
    """CCW in physical xy. Azimuth winding is undefined at either pole."""
    nan = float("nan")
    if not (valid[[0, -1], :].all() and valid[:, [0, -1]].all()):
        return nan, nan, nan
    ring = np.concatenate((n[0, :-1], n[:-1, -1], n[-1, :0:-1], n[:0:-1, 0]))
    mean = ring.mean(0)
    length = np.linalg.norm(mean)
    ref = mean / length if length > tol else ring[0]
    angular = np.arctan2(np.linalg.norm(np.cross(ring, ref), axis=1), ring @ ref)
    spread = float(np.degrees(angular.max()))
    equator = float(np.abs(ring[:, 2]).max())
    return spread, equator, _winding(ring, tol)


def diagnose(
    field: ArrayLike,
    *,
    order: Order,
    x: ArrayLike | None = None,
    y: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    min_norm: float = 0.0,
    boundary: Boundary = "open",
    periods: tuple[float, float] | None = None,
    tol: float = 1e-10,
) -> Diagnostic:
    """Diagnose a real (..., 3) field. Set order='yx' or 'xy' explicitly.

    mask=True means usable. Norm must exceed min_norm. Coordinates in the
    original storage order may ascend or descend. 'periodic' joins both axes,
    requires (Lx,Ly) and excludes duplicate endpoints. No boundary is filled.
    """
    return _compute(field, order, x, y, mask, min_norm, boundary, periods, tol)


def diagnose_stokes(
    stokes: ArrayLike,
    *,
    order: Order,
    x: ArrayLike | None = None,
    y: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    min_intensity: float = 0.0,
    min_dop: float = 0.0,
    dop_tol: float = 1e-6,
    min_norm: float = 0.0,
    boundary: Boundary = "open",
    periods: tuple[float, float] | None = None,
    tol: float = 1e-10,
) -> Diagnostic:
    """pypic (4, ny, nx) or (4, nx, ny). Use raw S0, e.g. normalize=False.

    Accept S0>min_intensity and min_dop<=|S|/S0<=1+dop_tol. Cutoffs are
    absolute in input units. Masked, dark and unpolarized are distinct.
    """
    s = _real(stokes, "stokes")
    if s.ndim != 3 or s.shape[0] != 4:
        raise ValueError("expected (4, ny, nx) or (4, nx, ny)")
    return _compute(
        np.moveaxis(s[1:], 0, -1),
        order,
        x,
        y,
        mask,
        min_norm,
        boundary,
        periods,
        tol,
        intensity=s[0],
        min_intensity=min_intensity,
        min_dop=min_dop,
        dop_tol=dop_tol,
    )


def _directions(
    f: np.ndarray,
    mask: np.ndarray,
    min_norm: float,
    s0: np.ndarray | None,
    min_intensity: float,
    min_dop: float,
    dop_tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify nodes before unit normalization, keeping one exclusion reason."""
    reason = np.zeros(mask.shape, np.uint8)

    def reject(where: np.ndarray, code: NodeStatus) -> None:
        reason[(reason == 0) & where] = code

    reject(~mask, NodeStatus.MASKED)
    norm = np.hypot(np.hypot(f[..., 0], f[..., 1]), f[..., 2])
    reject(~np.isfinite(f).all(-1) | ~np.isfinite(norm), NodeStatus.NONFINITE)
    if s0 is not None:
        reject(~np.isfinite(s0), NodeStatus.NONFINITE)
        reject((s0 < 0) | ((s0 == 0) & (norm > 0)), NodeStatus.UNPHYSICAL_STOKES)
        reject(s0 == 0, NodeStatus.NO_SIGNAL)
        reject(s0 <= min_intensity, NodeStatus.WEAK_INTENSITY)
    reject(norm == 0, NodeStatus.ZERO_VECTOR)
    reject(norm <= min_norm, NodeStatus.WEAK_VECTOR)
    if s0 is not None:
        with np.errstate(over="ignore"):
            degree = np.divide(norm, s0, out=np.zeros_like(norm), where=reason == 0)
        reject(degree < min_dop, NodeStatus.LOW_DOP)
        reject(degree > 1 + dop_tol, NodeStatus.UNPHYSICAL_STOKES)
    valid = reason == 0
    n = np.divide(f, norm[..., None], out=np.zeros_like(f), where=valid[..., None])
    return n, reason


def _compute(
    field: ArrayLike,
    order: Order,
    x: ArrayLike | None,
    y: ArrayLike | None,
    mask: ArrayLike | None,
    min_norm: float,
    boundary: Boundary,
    periods: tuple[float, float] | None,
    tol: float,
    *,
    intensity: np.ndarray | None = None,
    min_intensity: float = 0.0,
    min_dop: float = 0.0,
    dop_tol: float = 0.0,
) -> Diagnostic:
    f = _real(field, "field")
    if order not in ("xy", "yx") or f.ndim != 3 or f.shape[-1] != 3:
        raise ValueError("expected order='yx' or 'xy' and (...,3) field")
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be 'open' or 'periodic'")
    min_norm = _cut(min_norm, "min_norm")
    min_dop = _cut(min_dop, "min_dop")
    min_intensity = _cut(min_intensity, "min_intensity")
    dop_tol = _cut(dop_tol, "dop_tol")
    if min_dop > 1 or not 0 < tol < 1:
        raise ValueError("require min_dop <= 1, 0 < tol < 1")
    if mask is None:
        mask = np.ones(f.shape[:2], dtype=bool)
    mask = np.asarray(mask)
    if mask.shape != f.shape[:2] or mask.dtype.kind != "b":
        raise ValueError("mask must be boolean and match input spatial axes")
    if order == "xy":
        f, mask = f.swapaxes(0, 1), mask.T
        if intensity is not None:
            intensity = intensity.T
    x, sx = _axis(x, f.shape[1], "x")
    y, sy = _axis(y, f.shape[0], "y")
    f, mask = f[sy, sx], mask[sy, sx]
    n, reason = _directions(
        f, mask, min_norm, None if intensity is None else intensity[sy, sx], min_intensity, min_dop, dop_tol
    )
    valid = reason == NodeStatus.VALID
    flags = []
    if not valid.all():
        flags.append("missing_nodes")
    if boundary == "periodic":
        if periods is None or np.shape(periods) != (2,) or min(valid.shape) < 3:
            raise ValueError("periodic requires periods=(Lx,Ly), >=3 samples per axis")
        lx, ly = _real(periods, "periods")
        wx, wy = lx - (x[-1] - x[0]), ly - (y[-1] - y[0])
        if not (np.isfinite(wx) and np.isfinite(wy) and wx > 0 and wy > 0):
            raise ValueError("each period must exceed its sampled span, omit endpoint")
        dx, dy = np.r_[np.diff(x), wx], np.r_[np.diff(y), wy]
        n = np.pad(n, ((0, 1), (0, 1), (0, 0)), mode="wrap")
        valid = np.pad(valid, ((0, 1), (0, 1)), mode="wrap")
        spread = equator = winding = float("nan")
    else:
        if periods is not None:
            raise ValueError("periods apply only to periodic boundaries")
        dx, dy = np.diff(x), np.diff(y)
        spread, equator, winding = _rim(n, valid, tol)
        if not np.isfinite(spread):
            flags.append("missing_rim")
        elif spread > 1e-5:
            flags.append("nonconstant_rim")
    area = dy[:, None] * dx[None, :]
    if not (np.isfinite(area).all() and (area > 0).all() and np.isfinite(area.sum())):
        raise ValueError("invalid cell area, rescale coordinates")
    return _integrate(n, valid, area, tol, flags, x, y, reason, boundary, spread, equator, winding)


def _integrate(
    n: np.ndarray,
    valid: np.ndarray,
    area: np.ndarray,
    tol: float,
    flags: list[str],
    x: np.ndarray,
    y: np.ndarray,
    reason: np.ndarray,
    boundary: Boundary,
    spread: float,
    equator: float,
    winding: float,
) -> Diagnostic:
    """Integrate two spherical diagonals and the FD rule on identical support."""
    # a,b,c,d are lower left, lower right, upper right, upper left.
    a, b, c, d = n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]
    supported = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
    ab, bc, cd, da, ac, bd = (_dot(i, j) for i, j in ((a, b), (b, c), (c, d), (d, a), (a, c), (b, d)))
    nearest_anti = np.minimum.reduce([ab, bc, cd, da, ac, bd])
    max_edge = float("nan")
    if supported.any():
        max_edge = float(np.degrees(np.arccos(np.clip(nearest_anti[supported].min(), -1, 1))))
        if max_edge > 90.0:
            flags.append("large_edge")
    abc, p = _triangle(a, b, c, ab, bc, ac, tol)
    acd, q = _triangle(a, c, d, ac, cd, da, tol)
    abd, r = _triangle(a, b, d, ab, bd, da, tol)
    bcd, s = _triangle(b, c, d, bc, cd, bd, tol)
    ambiguous = supported & ((nearest_anti <= -1 + tol) | p | q | r | s)
    if ambiguous.any():
        flags.append("ambiguous_cells")
    usable = supported & ~ambiguous
    solid = np.where(usable, abc + acd, np.nan)
    other = np.where(usable, abd + bcd, np.nan)
    # Centered differences of the bilinear interpolant. Factors dx,dy cancel
    # with physical area. No masked values ever enter a retained stencil.
    gx = ((b - a) + (c - d)) * 0.5
    gy = ((d - a) + (c - b)) * 0.5
    fd = np.where(usable, _dot((a + b + c + d) * 0.25, np.cross(gx, gy)) / (4 * np.pi), np.nan)
    if usable.any():
        qs, qo, qf = (float(z[usable].sum()) for z in (solid, other, fd))
        l1 = float(np.abs(solid[usable] - other[usable]).sum())
        if np.any(np.abs(solid[usable] - other[usable]) > 1e-6):
            flags.append("diagonal_disagreement")
    else:
        flags.append("no_usable_cells")
        qs = qo = qf = l1 = float("nan")
    coverage = float(area[usable].sum() / area.sum())
    return Diagnostic(
        q_solid=qs,
        q_other=qo,
        q_fd=qf,
        diagonal_l1=l1,
        max_edge_deg=max_edge,
        coverage=coverage,
        complete=bool(usable.all()),
        boundary=boundary,
        rim_max_deg=spread,
        rim_abs_z_max=equator,
        rim_winding=winding,
        flags=tuple(flags),
        x=x,
        y=y,
        reason=reason,
        cell_area=area,
        usable=usable,
        ambiguous=ambiguous,
        solid=solid,
        other=other,
        fd=fd,
    )


def loop_metrics(vectors: ArrayLike, *, min_norm: float = 0.0, tol: float = 1e-10) -> dict[str, float]:
    """Inspect ordered samples on a closed loop, typically CCW in the plane.

    Pass (N,3), without a duplicated endpoint. Shrink the loop and refine
    jointly. Projected winding alone does not imply a full-vector singularity.
    """
    v = _real(vectors, "vectors")
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not 0 < tol < 1:
        raise ValueError("expected N>=3 samples (N,3), 0 < tol < 1")
    cutoff = _cut(min_norm, "min_norm")
    length = np.hypot(np.hypot(v[:, 0], v[:, 1]), v[:, 2])
    if not (np.isfinite(length) & (length > cutoff)).all():
        raise ValueError("loop passes through an undefined or unreliable direction")
    n = v / length[:, None]
    return dict(
        min_length=float(length.min()),
        concentration=float(np.linalg.norm(n.mean(0))),
        max_chord_from_first=float(np.linalg.norm(n - n[0], axis=1).max()),
        projected_winding=_winding(n, tol),
    )


__all__ = ["Diagnostic", "NodeStatus", "REASONS", "diagnose", "diagnose_stokes", "loop_metrics"]
