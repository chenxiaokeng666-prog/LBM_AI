"""Tests for the D2Q9 BGK LBM framework: mass conservation and the equilibrium round trip."""
import numpy as np

from lbm_ai.boundaries import BCs_periodic
from lbm_ai.core import equilibrium, macroscopic_observables
from lbm_ai.simulation import Simulation


def make_channel(nx, ny, tau, f_x, rho=1.0):
    """Channel with periodic x and solid top/bottom rows, forced in x."""
    force = np.zeros((2, ny, nx))
    force[0] = f_x
    sim = Simulation(nx, ny, tau, rho=rho, force=force)
    sim.wall[0, :] = True
    sim.wall[-1, :] = True
    sim.boundaries.insert(0, (np.zeros((ny, nx), dtype=bool), BCs_periodic))  # periodic hook first: its refill reproduces the old wrapped streaming before the wall hook writes
    return sim


def test_mass_conservation():
    """Fluid-only mass is conserved to machine precision over many steps: solid nodes
    hold non-physical parked populations, excluded from the quantity by design (D2)."""
    sim = make_channel(32, 16, 0.8, 1e-5)  # default rho=1.0 channel; one run suffices
    mass0 = macroscopic_observables(sim.f)[0][~sim.solid].sum()  # fluid-only mass: solid parked values excluded
    sim.run(500)
    mass1 = macroscopic_observables(sim.f)[0][~sim.solid].sum()  # fluid-only mass after the run
    assert abs(mass1 - mass0) <= 1e-12 * mass0  # fluid-only mass conserved to machine precision


def test_equilibrium_observables_round_trip():
    """equilibrium and macroscopic_observables are exact inverses: rho and u are recovered."""
    rng = np.random.default_rng(3)                          # fixed seed for reproducibility
    rho = 1.0 + rng.random((8, 8)) * 0.5                    # random positive density field
    u = rng.normal(scale=0.05, size=(2, 8, 8))              # small random velocity field (low-Mach)
    f = equilibrium(rho, u)                                 # populations from the equilibrium
    rho2, u2 = macroscopic_observables(f)                    # moments of those populations
    assert np.allclose(rho2, rho)                           # zeroth moment returns rho exactly
    assert np.allclose(u2, u)                               # first moment returns rho*u / rho = u exactly
