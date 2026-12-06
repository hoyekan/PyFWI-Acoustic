"""
To test wavelets
"""

import os
import sys
import numpy as np

# Allow running from tests/ without pip-installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyfwi_acoustic.acquisition import Source


def ricker(fdom: np.float32, dt: np.float32):
    src = Source(src_loc=np.array([[0, 0]]), dh=1.0, dt=dt)
    src.Ricker(fdom=fdom)
    return src.w


def test_ricker():
    fdom = 20.0
    dt = 0.004
    w = ricker(fdom=fdom, dt=dt)

    # Time vector for the standard Ricker wavelet
    t = np.arange(-1.0 / fdom, 1.0 / fdom + dt / 3, dt)

    # Exact mathematical definition
    w_exact = np.float32(
        (1.0 - 2.0 * (np.pi * fdom * t) ** 2) * np.exp(-((np.pi * fdom * t) ** 2))
    )

    # Use assert_allclose to safely compare float32 arrays
    np.testing.assert_allclose(w, w_exact, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    # Allows you to run this script directly to check if it passes
    test_ricker()
    print("Ricker wavelet test passed successfully!")
