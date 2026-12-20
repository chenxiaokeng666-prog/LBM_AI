"""Tests for plain-shift streaming and the explicit periodic hook BCs_periodic:
bitwise equivalence with the old np.roll streaming on fully periodic grids,
global mass conservation across the wrap, and edge-coverage validation errors."""

import numpy as np
import pytest

from lbm_ai.boundaries import BCs_periodic
from lbm_ai.core import c, collision_operator_BGK, equilibrium, macroscopic_observables
from lbm_ai.simulation import Simulation


def old_roll_stream(f):
    """Reference streaming: the old periodic np.roll implementation, no hooks."""
    out = np.empty_like(f)                                  # post-streaming state
    for i in range(len(c)):                                 # every D2Q9 population
        out[i] = np.roll(f[i], shift=(int(c[i, 1]), int(c[i, 0])), axis=(0, 1))  # one node along c_i with wrap-around
    return out


def make_periodic_sim(nx, ny, tau, u):
    """Fully periodic simulation: no solids, one explicit periodic hook, seeded velocity."""
    sim = Simulation(nx, ny, tau, rho=1.0)                  # default collision operator
    sim.boundaries = [(np.zeros((ny, nx), dtype=bool), BCs_periodic)]  # single explicit periodic hook
    sim.initialize(1.0, u)                                  # f = equilibrium(rho, u)
    return sim


def test_plain_shift_periodic_hook_bitwise_equivalent_to_roll():
    """On a fully periodic grid (no solids, periodic hook registered), plain-shift streaming
    plus BCs_periodic is bitwise identical to the old np.roll streaming: after several dozen
    steps the states must be exactly equal, not approximately."""
    nx, ny, tau = 16, 16, 0.8
    rng = np.random.default_rng(9)                          # fixed seed for reproducibility
    u = 0.01 * rng.normal(size=(2, ny, nx))                 # small random velocity field (low Mach)
    force = np.zeros((2, ny, nx))                           # zero force, matching Simulation's default
    f_ref = equilibrium(1.0, u)                             # reference initial state
    for _ in range(40):                                     # a few dozen steps
        f_post = collision_operator_BGK(f_ref, tau, force=force)  # collide (zero force, as Simulation does)
        f_ref = old_roll_stream(f_post)                     # old periodic np.roll streaming, no hooks
    sim = make_periodic_sim(nx, ny, tau, u)                 # new plain-shift + periodic-hook simulation
    sim.run(40)                                             # same number of steps
    assert np.array_equal(sim.f, f_ref)                     # bitwise identical states, exactly equal


def test_periodic_hook_conserves_mass_across_wrap():
    """The same fully periodic run conserves global mass to near machine precision:
    plain shift drops out-of-domain populations, and BCs_periodic refills every
    from-outside slot with the wrapped delivery, so no mass is lost at the wrap."""
    nx, ny, tau = 16, 16, 0.8
    rng = np.random.default_rng(9)                          # same seed as the equivalence test
    u = 0.01 * rng.normal(size=(2, ny, nx))                 # small random velocity field
    sim = make_periodic_sim(nx, ny, tau, u)                 # fully periodic simulation
    mass0 = float(macroscopic_observables(sim.f)[0].sum())  # global mass before the run
    sim.run(40)                                             # a few dozen steps across the wrap
    mass1 = float(macroscopic_observables(sim.f)[0].sum())  # global mass after the run
    assert abs(mass1 - mass0) <= 1e-12 * mass0              # global mass conserved to machine precision


def test_edge_coverage_validation_raises():
    """Edge-coverage validation: a fluid edge without the periodic hook raises ValueError on
    the first step, naming the edge; a partially solid edge without the hook raises as well."""
    sim = Simulation(8, 8, 0.8)                             # fresh simulation: empty wall, no periodic hook
    with pytest.raises(ValueError, match="bottom row"):     # first fluid edge is named in the error
        sim.step()                                          # first step triggers the lazy validation
    sim2 = Simulation(8, 8, 0.8)                            # second simulation for the partial-edge case
    sim2.wall[0, :] = True                                  # bottom row fully solid
    sim2.wall[-1, :] = True                                 # top row fully solid
    sim2.wall[1, 0] = True                                  # left column only partially solid (one node)
    with pytest.raises(ValueError, match="left column"):    # the partially solid edge is named
        sim2.step()                                         # first step triggers the lazy validation


def test_vorticity_and_okubo_weiss_bounded_no_wall_wrap():
    from lbm_ai.cases.fields import (
        okubo_weiss,
        okubo_weiss_bounded,
        vorticity,
        vorticity_bounded,
    )

    ny, nx = 8, 12
    y = np.arange(ny, dtype=float)[:, None]
    u = np.zeros((2, ny, nx))
    # Linear Couette-like shear u_x = 0.01 * y, u_y = 0 -> exact omega = -0.01 everywhere.
    u[0] = 0.01 * y

    omega_b = vorticity_bounded(u)
    assert np.allclose(omega_b, -0.01)
    # Periodic vorticity wraps across y=0 and y=-1 and gives the wrong sign at walls.
    omega_p = vorticity(u)
    assert omega_p[0, 0] > 0
    assert np.allclose(omega_b[1:-1, :], omega_p[1:-1, :])

    ow_b = okubo_weiss_bounded(u)
    ow_p = okubo_weiss(u)
    # Pure simple shear has s_s^2 - omega^2 = 0 everywhere, including at walls.
    assert np.allclose(ow_b, 0.0)
    assert np.allclose(ow_b[1:-1, :], ow_p[1:-1, :])


def test_experiment_uses_bounded_operators():
    from lbm_ai.cases import experiment

    cfg = experiment.Config(nx=16, ny=16, steps=2, log_every=1, snapshot_every=2)
    sim = experiment.build(cfg)
    sim.step()
    snap = experiment.snapshot(sim)
    diag = experiment.diagnostics(sim)
    assert np.all(np.isfinite(snap["vorticity"]))
    assert np.all(np.isfinite(snap["okubo_weiss"]))
    assert np.isfinite(diag["enstrophy"])
