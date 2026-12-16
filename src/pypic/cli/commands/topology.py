"""Implementation of the pypic topology command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, cast
from zipfile import BadZipFile

import typer


def register(app: typer.Typer) -> None:
    """Register the topology command without importing numerical dependencies."""

    @app.command("topology")
    def topology_cmd(
        snapshot: Annotated[
            Path,
            typer.Argument(
                exists=True, dir_okay=False, readable=True, help="NPZ input with x, y and one of stokes, field, spin."
            ),
        ],
        order: Annotated[str | None, typer.Option(help="Grid layout (yx or xy). Omit for particle rows.")] = None,
        intensity: Annotated[float, typer.Option(help="Minimum absolute Stokes intensity (exclusive).")] = 0.0,
        dop: Annotated[float, typer.Option(help="Minimum degree of polarization.")] = 0.0,
        min_norm: Annotated[float, typer.Option(help="Minimum vector norm or beam polarization (exclusive).")] = 0.0,
        min_neff: Annotated[float, typer.Option(help="Minimum effective count in each particle bin.")] = 1.0,
        periods: Annotated[
            tuple[float, float] | None, typer.Option(help="Physical periods Lx Ly. Omit for open boundaries.")
        ] = None,
        maps: Annotated[
            Path | None, typer.Option(help="New NPZ file for contribution maps, masks and metadata.")
        ] = None,
    ) -> None:
        """Print signed Skyrmion and Meron diagnostics as JSON."""
        import numpy as np

        from pypic.io.topology import analyze
        from pypic.physics.topology import Order

        if order not in ("yx", "xy", None):
            raise typer.BadParameter("Expected yx or xy", param_hint="--order")
        try:
            source = np.load(snapshot, allow_pickle=False)
            if not isinstance(source, np.lib.npyio.NpzFile):
                raise ValueError("Expected an NPZ snapshot")
            with source as data:
                report, arrays = analyze(
                    data,
                    order=cast(Order | None, order),
                    intensity=intensity,
                    dop=dop,
                    min_norm=min_norm,
                    min_neff=min_neff,
                    periods=periods,
                )
            info = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            if maps is not None:
                with maps.open("xb") as stream:
                    np.savez_compressed(stream, metadata=info, **cast(dict[str, Any], arrays))
        except (BadZipFile, EOFError, OSError, TypeError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(info)
