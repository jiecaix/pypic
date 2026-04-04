"""Implementation of the ``pypic info`` command."""

from __future__ import annotations

import typer
from rich.table import Table

from .._shared import console


def register(app: typer.Typer) -> None:
    """Register the ``info`` command on ``app``."""

    @app.command("info")
    def info_cmd() -> None:
        """Show a quick overview of the package modules."""

        table = Table(title="pypic modules")
        table.add_column("Module")
        table.add_column("Purpose")
        table.add_row("pypic.physics", "Polarization analysis, Stokes helpers, and particle-beam analysis")
        table.add_row("pypic.processing", "Resampling and coordinate transforms")
        table.add_row("pypic.plot", "Scientific plotting, color/style helpers, and animations")
        table.add_row("pypic.utils", "Small array utilities")
        console.print(table)
