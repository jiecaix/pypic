from __future__ import annotations

import numpy as np

from pypic.processing import affine_transform, downsample_nd_array, reduce_array


def test_affine_transform_returns_retarded_time_grid():
    z_axis = np.linspace(-2e-6, 2e-6, 6)
    time_axis = np.linspace(0.0, 5e-15, 5)
    grid_z, grid_t = np.meshgrid(z_axis, time_axis)
    field = np.cos(grid_z / np.ptp(z_axis)) * np.sin(2 * np.pi * grid_t / time_axis[-1])

    z_new, t_new, field_new = affine_transform(grid_z, grid_t, field)

    assert z_new.ndim == 1
    assert t_new.ndim == 1
    assert field_new.shape == (t_new.size, z_new.size)
    assert np.isfinite(field_new).all()


def test_downsample_helpers_average_neighbors():
    data = np.arange(16).reshape(4, 4)
    reduced = reduce_array(data)
    expected = np.array([[2.5, 4.5], [10.5, 12.5]])
    np.testing.assert_allclose(reduced, expected)

    downsampled = downsample_nd_array(np.arange(64).reshape(4, 4, 4), (2, 2, 2))
    assert downsampled.shape == (2, 2, 2)
