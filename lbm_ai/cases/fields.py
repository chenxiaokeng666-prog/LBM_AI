"""Shared periodic-field physics for case modules (fields computed with periodic
central differences, valid in fully periodic boxes) and shared wake-case helpers."""

import os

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
    """Fluid-only mass, kinetic energy, enstrophy, max |u| and max |u_y| of the current state."""
    rho, u = macroscopic_observables(sim.f)               # macroscopic fields from f
    speed = np.sqrt(np.sum(u * u, axis=0))               # |u| on the (ny, nx) grid
    omega = vorticity(u)                                 # vorticity field
    fluid = ~sim.solid                                   # fluid nodes = complement of the union solid mask
    return {
        "mass": float(rho[fluid].sum()),                 # fluid-only mass (solid nodes excluded)
        "ke": float(0.5 * np.sum(rho * speed ** 2)),     # global kinetic energy
        "enstrophy": float(0.5 * np.sum(rho * omega ** 2)),  # global enstrophy
        "u_max": float(speed.max()),                     # peak speed
        "uy_max": float(np.abs(u[1]).max()),             # peak |u_y|
    }


def vorticity_bounded(u):
    """Vorticity omega = du_y/dx - du_x/dy for domains periodic in x and bounded
    in y (e.g. bottom/top walls). Uses periodic central differences in x and
    non-periodic differences in y (central in the interior, one-sided at y=0
    and y=-1) so wall-adjacent nodes do not wrap across walls."""
    du_y_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0
    du_x_dy = np.gradient(u[0], axis=0)
    return du_y_dx - du_x_dy


def okubo_weiss_bounded(u):
    """Okubo-Weiss parameter W = s_n^2 + s_s^2 - omega^2 for domains periodic
    in x and bounded in y, using one-sided differences at y=0 and y=-1."""
    dux_dx = (np.roll(u[0], -1, axis=1) - np.roll(u[0], 1, axis=1)) / 2.0
    dux_dy = np.gradient(u[0], axis=0)
    duy_dx = (np.roll(u[1], -1, axis=1) - np.roll(u[1], 1, axis=1)) / 2.0
    duy_dy = np.gradient(u[1], axis=0)
    s_n = dux_dx - duy_dy
    s_s = dux_dy + duy_dx
    omega = duy_dx - dux_dy
    return s_n ** 2 + s_s ** 2 - omega ** 2


def bounded_diagnostics(sim):
    """Fluid-only mass, kinetic energy, enstrophy (via vorticity_bounded), max |u|
    and max |u_y| for domains periodic in x and bounded in y."""
    rho, u = macroscopic_observables(sim.f)
    speed = np.sqrt(np.sum(u * u, axis=0))
    omega = vorticity_bounded(u)
    fluid = ~sim.solid
    return {
        "mass": float(rho[fluid].sum()),
        "ke": float(0.5 * np.sum(rho * speed ** 2)),
        "enstrophy": float(0.5 * np.sum(rho * omega ** 2)),
        "u_max": float(speed.max()),
        "uy_max": float(np.abs(u[1]).max()),
    }


def shedding_estimates(history, log_every, D, nu):
    """Developed-window through-flow velocity, Reynolds number, shedding frequency
    and Strouhal number from a wake-probe history: U is the mean u_x over the second
    half of the history, f comes from the zero crossings of the evenly sampled
    probe-uy trace there (two crossings per cycle), St = f*D/U.
    Returns (U, Re, f, St); f and St are 0 when the trace has no crossings or span."""
    developed = history[len(history) // 2:]                 # developed window: the wake needs time to reach the street
    U = float(np.mean([row["mean_ux"] for row in developed]))  # developed mean through-flow velocity
    Re = U * D / nu                                        # cylinder Reynolds number
    even = [(row["step"], row["probe_uy"]) for row in developed
            if row["step"] % log_every == 0 and row["step"] > 0]  # evenly spaced probe samples
    crossings = sum(1 for (_, a), (_, b) in zip(even, even[1:]) if a * b < 0.0)  # zero crossings of the probe trace
    span = even[-1][0] - even[0][0] if len(even) > 1 else 0  # sampled time span in steps
    f = crossings / 2.0 / span if span > 0 else 0.0         # shedding frequency, cycles per step
    St = f * D / U if U > 0.0 else 0.0                     # Strouhal number
    return U, Re, f, St


def save_flow_snapshots(snapshots, outdir, prefix):
    """Save the standard vorticity/u_x/u_y cell-colored PNGs per snapshot (keys
    "step", "velocity", "vorticity"), with the vorticity color limit shared across
    frames for comparability. Returns the number of snapshots written."""
    from .. import plotting                                 # lazy: matplotlib is an optional dependency
    n = len(snapshots["step"])
    omega_lim = max((float(np.max(np.abs(snapshots["vorticity"][i]))) for i in range(n)),
                    default=0.0)                            # shared +/- limit for frame comparability
    for idx, step in enumerate(snapshots["step"]):           # cell-colored fields per snapshot
        for name, field, label, cmap, vlim in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r", omega_lim),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm", None),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm", None),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"{prefix}_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap, vlim=vlim)
    return n
