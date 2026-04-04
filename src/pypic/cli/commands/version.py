"""Implementation of the ``pypic version`` command."""

from __future__ import annotations

import typer

from pypic import __version__

from .._shared import console


def register(app: typer.Typer) -> None:
    """Register the ``version`` command on ``app``."""

    @app.command("version")
    def version_cmd() -> None:
        """Print the installed package version."""

        console.print(__version__)
