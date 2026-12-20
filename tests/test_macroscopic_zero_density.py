"""Regression tests for zero and negative density in macroscopic_observables."""
import numpy as np

from lbm_ai.core import macroscopic_observables


def test_macroscopic_observables_zero_density_nonzero_momentum():
    f = np.zeros((9, 1, 1))
    f[1, 0, 0] = 1.0
    f[3, 0, 0] = -1.0  # rho = 0, momentum = (2, 0)
    rho, u = macroscopic_observables(f)
    assert np.allclose(rho, 0.0)
    assert np.allclose(u, 0.0)


def test_macroscopic_observables_negative_density_returns_zero_velocity():
    f = np.zeros((9, 1, 1))
    f[0, 0, 0] = -2.0
    f[1, 0, 0] = 1.0  # rho = -1 < 0, momentum = (1, 0)
    rho, u = macroscopic_observables(f)
    assert np.allclose(rho, -1.0)
    assert np.allclose(u, 0.0)
