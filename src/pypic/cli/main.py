"""Main entrypoint for the pypic CLI."""

from __future__ import annotations

import typer

from .commands.info import register as register_info_command
from .commands.version import register as register_version_command

app = typer.Typer(no_args_is_help=True)

register_info_command(app)
register_version_command(app)

__all__ = ["app"]
