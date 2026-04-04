from __future__ import annotations

import numpy as np

from pypic.physics import Constants, stokes_from_ellipse
from pypic.processing import reduce_array
from pypic.utils import cell_bounds


def main() -> None:
    constants = Constants()
    print(f"Unit conversion: 1 lambda_L -> {constants.um:.3f} um")

    psi = np.array([[0.25]])
    chi = np.array([[0.10]])
    stokes = stokes_from_ellipse(psi, chi)
    s1, s2, s3 = (float(stokes[index, 0, 0]) for index in range(1, 4))
    print(f"Stokes point: ({s1:.3f}, {s2:.3f}, {s3:.3f})")

    data = np.arange(16).reshape(4, 4)
    reduced = reduce_array(data)
    print(f"Reduced field shape: {reduced.shape}")

    x = np.linspace(-2.0, 2.0, 5)
    print(f"Cell bounds: {cell_bounds(x)}")


if __name__ == "__main__":
    main()
