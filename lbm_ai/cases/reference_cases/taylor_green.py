"""Case: 2D decaying Taylor-Green vortex in a fully periodic box (no walls, no force)."""

import os
from dataclasses import dataclass

import numpy as np

from ...boundaries import BCs_periodic
from ...core import macroscopic_observables
from ...simulation import Simulation
from ..base import CaseConfig
from ..fields import periodic_diagnostics as diagnostics  # shared periodic diagnostics
from ..fields import vorticity  # shared periodic vorticity, used by snapshot


@dataclass
class Config(CaseConfig):
    nx: int = 64
    ny: int = 64
    tau: float = 0.8                # nu = 0.1; KE e-fold time ~ 1/(2*nu*(kx^2+ky^2)) ~ 259 steps
    rho: float = 1.0
    u0: float = 0.05                # peak speed; Mach ~ 0.087 < 0.1
    steps: int = 2000
    log_every: int = 200
    snapshot_every: int = 400
    outdir: str = "outputs/taylor_green"


def initial_velocity(nx, ny, u0):
    """Single-cell Taylor-Green vortex u_x = u0*cos(k_x x)*sin(k_y y), u_y = -u0*sin(k_x x)*cos(k_y y).

    Returns u of shape (2, ny, nx) with k_x = 2*pi/nx and k_y = 2*pi/ny, so the field is
    exactly periodic on the node grid. It is divergence-free and its nonlinear term is a
    pure gradient (absorbed by pressure), so the exact Navier-Stokes solution decays
    exponentially without changing shape: u(t) = u(0)*exp(-nu*(k_x^2+k_y^2)*t).
    """
    kx = 2.0 * np.pi / nx                         # x wavenumber: one full period across the box
    ky = 2.0 * np.pi / ny                         # y wavenumber: one full period across the box
    x = np.arange(nx)[None, :]                    # (1, nx) column indices
    y = np.arange(ny)[:, None]                    # (ny, 1) row indices
    u = np.empty((2, ny, nx))                     # velocity components on the (ny, nx) grid
    u[0] = u0 * np.cos(kx * x) * np.sin(ky * y)   # u_x: cos in x, sin in y
    u[1] = -u0 * np.sin(kx * x) * np.cos(ky * y)  # u_y: -sin in x, cos in y: divergence-free pair
    return u


def ke_decay_rate(cfg, sim):
    """Analytic kinetic-energy decay rate 2*nu*(k_x^2 + k_y^2) per step (dx = dt = 1)."""
    kx = 2.0 * np.pi / cfg.nx                     # x wavenumber
    ky = 2.0 * np.pi / cfg.ny                     # y wavenumber
    return 2.0 * sim.nu * (kx ** 2 + ky ** 2)     # ke(t) = ke(0)*exp(-rate*t), t in steps


def build(cfg):
    """Build the fully periodic box initialized with the single-cell Taylor-Green vortex."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)  # periodic BGK box
    sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic)]  # fully periodic: one explicit periodic hook
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0))  # f = f_eq(rho, u_TG)
    return sim


def snapshot(sim):
    """Velocity and vorticity fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    _, u = macroscopic_observables(sim.f)
    return {"velocity": u, "vorticity": vorticity(u)}


def finalize(sim, history, snapshots, cfg, outdir):
    """Compare the measured KE decay against the analytic exponential and save field PNGs."""
    from ... import plotting

    rate = ke_decay_rate(cfg, sim)                          # analytic KE decay rate per step
    steps = [row["step"] for row in history]                # logged steps
    ke = [row["ke"] for row in history]                     # measured KE at those steps
    ke_analytic = [ke[0] * np.exp(-rate * s) for s in steps]  # exact NS prediction, anchored on the step-0 KE
    fitted = -np.polyfit(steps, np.log(ke), 1)[0]            # measured decay rate: negated slope of log(KE) vs step (positive, comparable to `rate`)
    print(f"analytic KE decay rate = 2*nu*(kx^2+ky^2) = {rate:.6e} per step "
          f"(fitted {fitted:.6e}, nu = {sim.nu:.6f})")      # the validation number of this case
    _, u = macroscopic_observables(sim.f)                   # final simulated velocity field
    u_ana = initial_velocity(cfg.nx, cfg.ny, cfg.u0) * np.exp(-0.5 * rate * cfg.steps)  # exact NS velocity at t = steps (u decays at rate/2)
    print(f"final max |u_sim - u_analytic| = {np.max(np.abs(u - u_ana)):.6e} (u0 = {cfg.u0})")  # field-level check
    for idx, step in enumerate(snapshots["step"]):          # cell-colored fields per snapshot
        for name, field, label, cmap in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r"),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm"),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm"),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"tg_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap)
    plotting.save_profile(steps, ke, os.path.join(outdir, "tg_energy.png"),
                          "Taylor-Green KE decay", "step", "ke",
                          ref_y=ke_analytic,
                          ref_label=f"analytic ke0*exp(-2*nu*(kx^2+ky^2)*t), nu = {sim.nu:.6f}")  # step on the x-axis, analytic overlay on the same step grid
    print(f"saved 3 cell-colored field PNGs for each of {len(snapshots['step'])} snapshots "
          f"and tg_energy.png in {outdir}")
