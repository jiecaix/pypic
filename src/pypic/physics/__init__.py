"""Physics-oriented helpers for polarization and particle-beam analysis."""

from .constants import Constants
from .particles import calculate_emittance_spot, extract_accelerated_electrons
from .polarization import (
    calculate_ellipse_angles,
    ellipse_from_stokes,
    generate_rotated_ellipse,
    get_ellipse,
    get_skyrmion_number,
    polarization_degree,
    stokes_from_ellipse,
    stokes_from_fields,
)

__all__ = [
    "Constants",
    "calculate_ellipse_angles",
    "calculate_emittance_spot",
    "ellipse_from_stokes",
    "extract_accelerated_electrons",
    "generate_rotated_ellipse",
    "get_ellipse",
    "get_skyrmion_number",
    "polarization_degree",
    "stokes_from_ellipse",
    "stokes_from_fields",
]
