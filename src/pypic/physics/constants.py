"""Physical constants used across the package."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi


@dataclass(slots=True)
class Constants:
    """Unit conversion helpers used by the original project."""

    lambda_L: float = 0.8
    wavelength: float = field(init=False)
    c: float = field(init=False, default=1.0)
    um: float = field(init=False)
    fs: float = field(init=False)

    def __post_init__(self) -> None:
        self.wavelength = 2 * pi
        self.um = self.wavelength / self.lambda_L
        self.fs = 0.3 * self.um / self.c


__all__ = ["Constants"]
