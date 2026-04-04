"""Font helpers for Matplotlib figures."""

from __future__ import annotations

from matplotlib import rcParams

font_params: dict[str, object] = {
    "figure.figsize": (4, 3),
    "font.family": "Times New Roman",
    "font.size": 16,
    "font.weight": "normal",
    "mathtext.fontset": "stix",
}


def set_font(params: dict[str, object] | None = None) -> None:
    """Apply the project's default font configuration."""

    rcParams.update(font_params if params is None else params)


__all__ = ["font_params", "set_font"]
