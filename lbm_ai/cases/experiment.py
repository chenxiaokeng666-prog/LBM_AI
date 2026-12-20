"""Case: playground for trying boundary-condition and initial-velocity
combinations. A uniform stream plus a small sinusoidal u_y seed flows over
a no-slip bottom wall and a free-slip top wall, with no body force."""

import os  # path joins for output filenames
from dataclasses import dataclass  # Config is a dataclass

import numpy as np  # array math for the initial velocity

from ..core import equilibrium, macroscopic_observables  # f_eq and rho, u from f
from ..boundaries import BCs_no_slip, BCs_free_slip, BCs_periodic  # wall and periodic boundary conditions
from ..simulation import Simulation  # sim object built in build()
from .base import CaseConfig  # shared run-control fields
from .fields import okubo_weiss, periodic_diagnostics as diagnostics, vorticity  # shared periodic-field physics


@dataclass
class Config(CaseConfig):
    nx: int = 96
    ny: int = 96
    tau: float = 0.505               # nu = (tau - 0.5) / 3 = 0.0017
    rho: float = 1.0
    u0: float = 0.05                 # stream speed; Mach ~ 0.087 < 0.1
    seed_amplitude: float = 0.01     # u_y seed amplitude, fraction of u0
    steps: int = 200
    log_every: int = 10
    snapshot_every: int = 10
    outdir: str = "outputs/experiment"


def initial_velocity(nx, ny, u0, seed_amplitude):
    """Uniform u_x stream plus a sinusoidal u_y seed that breaks x-mirror
    symmetry, shape (2, ny, nx)."""
    u = np.empty((2, ny, nx))
    u[0] = u0
    u[1] = seed_amplitude * u0 * np.sin(2.0 * np.pi * np.arange(nx) / nx)
    return u


def exact_mass(bc):
    """Wrap a wall bc so its net mass change is subtracted from the solid nodes' rest
    populations, keeping global mass exact; the fluid update is identical to the wrapped bc."""
    def wrapped(f, f_post, mask, solid=None):
        g = bc(f, f_post, mask, solid)              # fluid update identical to the wrapped hook
        delta = float(g.sum() - f.sum())            # net mass the hook injected
        n = int(mask.sum())                         # solid nodes to park the compensation in
        if n:                                       # guard: an empty mask injects nothing
            g[0, mask] -= delta / n                 # park the opposite amount in the solid rest populations
        return g                                    # post-boundary state, global mass unchanged
    return wrapped                                  # closure capturing the wrapped hook


def build(cfg):
    """Build the closed box with a no-slip bottom wall and a free-slip top
    wall, initialized with the seeded uniform stream."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)
    mask_bottom = np.zeros((cfg.ny, cfg.nx), dtype=bool)
    mask_bottom[0, :] = True    # bottom wall row -> no-slip
    mask_top = np.zeros((cfg.ny, cfg.nx), dtype=bool)
    mask_top[-1, :] = True      # top wall row -> free-slip
    sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic), (mask_bottom, exact_mass(BCs_no_slip)), (mask_top, exact_mass(BCs_free_slip))]  # periodic hook first: its refill reproduces the old wrapped streaming, then the exact-mass walls overwrite their targets
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0, cfg.seed_amplitude))
    return sim


def snapshot(sim):
    """Velocity, vorticity, Okubo-Weiss, speed, enstrophy density and
    non-equilibrium fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    rho, u = macroscopic_observables(sim.f)
    omega = vorticity(u)
    speed = np.hypot(u[0], u[1])
    f_eq = equilibrium(rho, u)
    noneq = np.sqrt(np.sum((sim.f - f_eq) ** 2, axis=0))  # ||f - f_eq||_2 over 9 populations
    return {
        "velocity": u,
        "vorticity": omega,
        "okubo_weiss": okubo_weiss(u),          # W = s^2 - omega^2
        "speed": speed,
        "enstrophy_density": 0.5 * omega ** 2,  # local enstrophy per cell
        "non_equilibrium": noneq,
    }


def finalize(sim, history, snapshots, cfg, outdir):
    """Save cell-colored vorticity/Okubo-Weiss/speed/enstrophy-density/
    non-equilibrium/u_x/u_y PNGs plus the KE/enstrophy history plot."""
    from .. import plotting

    steps = snapshots["step"]
    for idx, step in enumerate(steps):
        for name, field, label, cmap in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r"),
            ("okubo_weiss", snapshots["okubo_weiss"][idx], "W = s^2 - omega^2", "RdBu_r"),
            ("speed", snapshots["speed"][idx], "|u|", "viridis"),
            ("enstrophy_density", snapshots["enstrophy_density"][idx], "0.5*omega^2", "inferno"),
            ("non_equilibrium", snapshots["non_equilibrium"][idx], "|f - f_eq|", "plasma"),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm"),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm"),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"turb_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap)
    plotting.save_history(history, ["ke", "enstrophy"],
                          os.path.join(outdir, "turb_energy.png"),
                          "Experiment: seeded stream over mixed-slip walls")
    print(f"saved 7 cell-colored field PNGs (vorticity, okubo_weiss, speed, enstrophy_density, "
          f"non_equilibrium, velocity_x, velocity_y) for each of {len(steps)} snapshots "
          f"(steps {', '.join(str(int(s)) for s in steps)}) and turb_energy.png in {outdir}")
