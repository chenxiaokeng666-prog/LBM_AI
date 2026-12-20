"""Case: 2D flow past a circular cylinder in a force-driven periodic channel:
a Kármán vortex street above the critical Reynolds number. Caveats: the boolean
mask makes a staircase cylinder, the periodic channel lets the wake wrap into
the upstream flow, and the shared periodic vorticity is qualitative at the
wall-adjacent rows (interior wake values are fine)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_no_slip, BCs_periodic
from ..core import macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig
from .fields import save_flow_snapshots, shedding_estimates, vorticity  # shared helpers, vorticity used by snapshot


@dataclass
class Config(CaseConfig):
    nx: int = 512
    ny: int = 128
    tau: float = 0.53              # nu = 0.01; measured Re ~ 54 on the defaults (the unobstructed-channel estimate ~66 drops once the wake's drag develops)
    rho: float = 1.0
    force_x: float = 2.5e-7        # sustains u_max ~ 0.05 (Ma ~ 0.09) in the unobstructed channel
    radius: float = 10.0           # obstacle radius in lattice units (D = 20, blockage ~ 16%)
    seed: float = 0.01             # symmetry-breaking u_y seed amplitude, fraction of u_max
    steps: int = 20000
    log_every: int = 100           # samples the probe ~20-25x per shedding period (T ~ 3000-3500 steps)
    snapshot_every: int = 1000
    outdir: str = "outputs/cylinder"

    def __post_init__(self):
        super().__post_init__()                       # base run-control validation first
        cx, cy = self.nx // 4, self.ny // 2           # same cylinder center as build and probe
        reach = min(cx, cy, self.nx - 1 - cx, self.ny - 1 - cy)  # centre-to-edge distances bounding the disk
        if self.radius > reach:                       # the staircase disk occupies nodes up to ceil(radius)-1 from the centre, which must stay strictly inside the grid
            raise ValueError(f"radius = {self.radius} does not fit inside the grid: "
                             f"at most {reach} at this centre; reduce radius or enlarge the grid")


def build(cfg):
    """Build the forced channel with a circular no-slip obstacle, initialized at
    the analytic parabolic profile so the wake develops without a channel spin-up."""
    force = np.zeros((2, cfg.ny, cfg.nx))          # body force field, shape (2, ny, nx)
    force[0] = cfg.force_x                         # uniform body force in x sustains the flow
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho, force=force)  # channel with forcing
    sim.wall[0, :] = True                          # no-slip bottom wall row
    sim.wall[-1, :] = True                         # no-slip top wall row
    x = np.arange(cfg.nx)[None, :]                 # (1, nx) column indices
    y = np.arange(cfg.ny)[:, None]                 # (ny, 1) row indices
    cx, cy = cfg.nx // 4, cfg.ny // 2              # obstacle center: a quarter into the domain, mid-height
    sim.wall |= (x - cx) ** 2 + (y - cy) ** 2 < cfg.radius ** 2  # circular obstacle merged into the wall mask
    sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic), (sim.wall, BCs_no_slip)]  # periodic hook first: its refill reproduces the old wrapped streaming, then the wall hook overwrites its targets
    H_eff = cfg.ny - 2                             # wall planes half a lattice spacing outside the solid rows
    y_c = (cfg.ny - 1) / 2.0                       # center of the fluid band between the solid rows
    u_max = cfg.force_x * H_eff ** 2 / (8.0 * sim.nu)  # analytic centerline velocity of the unobstructed channel
    u0 = np.zeros((2, cfg.ny, cfg.nx))             # initial velocity field, shape (2, ny, nx)
    u0[0] = u_max * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # parabolic profile: start near the channel steady state
    u0[1] = cfg.seed * u_max * np.sin(2.0 * np.pi * x / cfg.nx)  # deterministic seed: a mirror-symmetric grid (odd ny) would never shed
    sim.initialize(cfg.rho, u0)                    # f = equilibrium(rho, u0)
    sim.probe = probe(cfg)                         # wake-centerline probe node (row, column), read by diagnostics
    return sim


def probe(cfg):
    """Probe node on the wake centerline: (row, column) = (ny/2, 3/4 nx)."""
    return cfg.ny // 2, int(0.75 * cfg.nx)        # (row, column) of the probe, mid-height, three quarters downstream


def diagnostics(sim):
    """Fluid-only mass, max |u|, mean u_x (fluid nodes only) and the wake-centerline probe u_y."""
    rho, u, u_max, mean_ux = sim.flow_observables()  # scalars exclude the solid mask (walls + cylinder)
    py, px = sim.probe                              # probe row/column stored by build
    probe_uy = float(u[1, py, px])                  # u_y at the wake-centerline probe
    return {"mass": float(rho[~sim.solid].sum()), "u_max": u_max, "mean_ux": mean_ux, "probe_uy": probe_uy}  # fluid-only mass


def snapshot(sim):
    """Velocity and vorticity fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    _, u = macroscopic_observables(sim.f)
    return {"velocity": u, "vorticity": vorticity(u)}


def finalize(sim, history, snapshots, cfg, outdir):
    """Estimate Re and the Strouhal number from the probe trace and save field PNGs."""
    from .. import plotting

    D = 2.0 * cfg.radius                                   # cylinder diameter in lattice units
    U, Re, f, St = shedding_estimates(history, cfg.log_every, D, sim.nu)  # shared wake estimates
    print(f"Re = U*D/nu = {Re:.1f} (U = {U:.6f}, D = {D:.0f}, nu = {sim.nu:.4f}); "
          f"shedding f = {f:.3e} per step, St = f*D/U = {St:.3f} "
          f"(St = 0: sub-critical, or an under-developed/under-sampled wake — run longer to distinguish)")  # the measurement of this case
    n = save_flow_snapshots(snapshots, outdir, "cyl")       # shared vorticity/u_x/u_y PNGs per snapshot
    plotting.save_history(history, ["probe_uy", "mean_ux"],
                          os.path.join(outdir, "cylinder_probe.png"),
                          "Cylinder wake: probe u_y and mean u_x")  # the oscillation trace is the shedding evidence
    print(f"saved 3 cell-colored field PNGs for each of {n} snapshots "
          f"and cylinder_probe.png in {outdir}")
