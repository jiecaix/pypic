from __future__ import annotations

import numpy as np

from pypic.physics.polarization import (
    calculate_ellipse_angles,
    ellipse_from_stokes,
    polarization_degree,
    stokes_from_ellipse,
)


def test_polarization_round_trip_from_stokes():
    psi = np.array([[0.1]])
    chi = np.array([[0.2]])
    stokes = stokes_from_ellipse(psi, chi)
    recovered = ellipse_from_stokes(stokes)
    np.testing.assert_allclose(recovered[0], psi, atol=1e-7)
    np.testing.assert_allclose(recovered[1], chi, atol=1e-7)


def test_calculate_ellipse_angles_returns_expected_shape():
    amplitude_x = np.ones((2, 2))
    amplitude_y = np.ones((2, 2))
    phase_x = np.zeros((2, 2))
    phase_y = np.pi / 2 * np.ones((2, 2))
    psi, chi = calculate_ellipse_angles(amplitude_x, amplitude_y, phase_x, phase_y)
    assert psi.shape == chi.shape == (2, 2)


def test_polarization_degree_for_fully_polarized_light():
    degree = polarization_degree(np.array([1.0]), np.array([0.5]), np.array([0.5]), np.array([np.sqrt(0.5)]))
    assert np.isclose(degree, 1.0)
