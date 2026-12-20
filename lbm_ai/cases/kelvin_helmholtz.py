"""Case: 2D Kelvin-Helmholtz instability in a fully periodic box (no walls, no force)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_periodic
from ..core import macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig
from .fields import periodic_diagnostics as diagnostics  # shared periodic diagnostics
from .fields import vorticity  # shared periodic vorticity, used by snapshot


@dataclass
class Config(CaseConfig):
    nx: int = 128
    ny: int = 128
    tau: float = 0.502
    rho: float = 1.0
    u0: float = 0.05                # stream speed; Mach ~ 0.087 < 0.1
    delta: float = 4.0              # shear layer half-width in lattice units
    amplitude: float = 5e-4         # seed perturbation amplitude, 0.01*u0
    steps: int = 3000
    log_every: int = 500
    snapshot_every: int = 500
    outdir: str = "outputs/kelvin_helmholtz"


def initial_velocity(nx, ny, u0, delta, amplitude):
    """Counter-flowing smooth streams u_x(y) = u0*tanh(ny/(2*pi*delta)*sin(2*pi*y/ny)) plus seed u_y(x).

    Returns u of shape (2, ny, nx). The smooth periodic profile has flat +-u0 plateaus and
    tanh shear layers of half-width delta at y = ny/2 and across the y = 0/ny periodic wrap,
    the same geometry as the old step profile but without the one-node discontinuity.
    """
    y = np.arange(ny)[:, None]          # (ny, 1) row indices
    x = np.arange(nx)[None, :]          # (1, nx) column indices
    u = np.empty((2, ny, nx))           # velocity components on the (ny, nx) grid
    u[0] = u0 * np.tanh(ny / (2.0 * np.pi * delta)  # smooth periodic shear: +u0 below
                         * np.sin(2.0 * np.pi * y / ny))  # y=ny/2, -u0 above, layers at ny/2 and wrap
    u[1] = amplitude * np.sin(4.0 * np.pi * x / nx)  # seed at the most amplified wavelength (m=2)
    return u


def build(cfg):
    """Build the fully periodic box initialized with the smooth shear layer plus sine seed."""
    amplitude = cfg.amplitude if cfg.amplitude is not None else 0.01 * cfg.u0  # seed fallback
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)  # periodic BGK box
    sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic)]  # fully periodic: one explicit periodic hook
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0, cfg.delta, amplitude))  # f = f_eq(rho, u)
    return sim


def snapshot(sim):
    """Velocity and vorticity fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    _, u = macroscopic_observables(sim.f)
    return {"velocity": u, "vorticity": vorticity(u)}


def finalize(sim, history, snapshots, cfg, outdir):
    """Save cell-colored vorticity/u_x/u_y PNGs plus the KE/enstrophy history plot."""
    from .. import plotting

    steps = snapshots["step"]
    for idx, step in enumerate(steps):
        for name, field, label, cmap in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r"),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm"),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm"),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"kh_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap)
    plotting.save_history(history, ["ke", "enstrophy"],
                          os.path.join(outdir, "kh_energy.png"),
                          "Kelvin-Helmholtz growth")
    print(f"saved 3 cell-colored field PNGs for each of {len(steps)} snapshots "
          f"(steps {', '.join(str(int(s)) for s in steps)}) and kh_energy.png in {outdir}")
