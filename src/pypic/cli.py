"""Console script for pypic."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from pypic import __version__

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command("version")
def version_cmd() -> None:
    """Print the installed package version."""

    console.print(__version__)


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
