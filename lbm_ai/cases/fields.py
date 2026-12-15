"""Shared periodic-field physics for case modules (fields computed with periodic
central differences, valid in fully periodic boxes)."""

import numpy as np  # array math for the periodic differences

from ..core import macroscopic_observables  # rho, u from f


def vorticity(u):
    """Vorticity omega = du_y/dx - du_x/dy of a (2, ny, nx) velocity field, using
    periodic central differences (np.roll) so the periodic y wrap is exact."""
    du_y_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0  # du_y/dx, periodic in x
    du_x_dy = (np.roll(u[0], -1, axis=0) - np.roll(u[0], 1, axis=0)) / 2.0  # du_x/dy, periodic in y
    return du_y_dx - du_x_dy  # omega on the (ny, nx) grid


def okubo_weiss(u):
    """Okubo-Weiss parameter W = s_n^2 + s_s^2 - omega^2 of a (2, ny, nx) field,
    negative inside coherent vortices (rotation-dominated), positive in the
    strain-dominated filaments between them, via periodic central differences."""
    dux_dx = (np.roll(u[0], -1, axis=1) - np.roll(u[0], 1, axis=1)) / 2.0  # du_x/dx
    dux_dy = (np.roll(u[0], -1, axis=0) - np.roll(u[0], 1, axis=0)) / 2.0  # du_x/dy
    duy_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0  # du_y/dx
    duy_dy = (np.roll(u[1], -1, axis=0) - np.roll(u[1], 1, axis=0)) / 2.0  # du_y/dy
    s_n = dux_dx - duy_dy                                # normal strain
    s_s = dux_dy + duy_dx                                # shear strain
    omega = duy_dx - dux_dy                              # vorticity (same as vorticity())
    return s_n ** 2 + s_s ** 2 - omega ** 2              # < 0: rotation, > 0: strain


def periodic_diagnostics(sim):
    """Mass, kinetic energy, enstrophy, max |u| and max |u_y| of the current state."""
    rho, u = macroscopic_observables(sim.f)               # macroscopic fields from f
    speed = np.sqrt(np.sum(u * u, axis=0))               # |u| on the (ny, nx) grid
    omega = vorticity(u)                                 # vorticity field
    return {
        "mass": float(rho.sum()),                        # total mass (conserved)
        "ke": float(0.5 * np.sum(rho * speed ** 2)),     # global kinetic energy
        "enstrophy": float(0.5 * np.sum(rho * omega ** 2)),  # global enstrophy
        "u_max": float(speed.max()),                     # peak speed
        "uy_max": float(np.abs(u[1]).max()),             # peak |u_y|
    }
