"""Case: 2D flow past a circular cylinder in a force-driven periodic channel:
a Kármán vortex street above the critical Reynolds number. Caveats: the boolean
mask makes a staircase cylinder, the periodic channel lets the wake wrap into
the upstream flow, and the shared periodic vorticity is qualitative at the
wall-adjacent rows (interior wake values are fine)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_check_mask, BCs_no_slip
from ..core import macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig
from .fields import vorticity  # shared periodic vorticity, used by snapshot


def BCs_no_slip_exact_mass(f, f_post, mask):
    """Half-way bounce-back with exact global-mass bookkeeping: the fluid update is
    identical to BCs_no_slip, and the hook's net mass change is subtracted from the
    solid nodes' rest populations, which the fluid never reads (rest populations do
    not stream, solid nodes are not collided, and hooks only write fluid nodes)."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = BCs_no_slip(f, f_post, mask)                         # the usual half-way bounce-back on the fluid nodes
    delta = float(g.sum() - f.sum())                        # net mass the hook injected into the fluid
    n = int(mask.sum())                                     # number of solid nodes in the mask
    if n:                                                   # guard: an empty mask injects nothing
        g[0, mask] -= delta / n                            # park the opposite amount in the solid rest populations
    return g                                                # post-boundary state, global mass unchanged


@dataclass
class Config(CaseConfig):
    nx: int = 512
    ny: int = 128
    tau: float = 0.53              # nu = 0.01; Re ~ 65-100 with the default force and radius
    rho: float = 1.0
    force_x: float = 2.5e-7        # sustains u_max ~ 0.05 (Ma ~ 0.09) in the unobstructed channel
    radius: float = 10.0           # obstacle radius in lattice units (D = 20, blockage ~ 16%)
    seed: float = 0.01             # symmetry-breaking u_y seed amplitude, fraction of u_max
    steps: int = 20000
    log_every: int = 100           # samples the probe ~20-25x per shedding period (T ~ 3000-3500 steps)
    snapshot_every: int = 2000
    outdir: str = "outputs/cylinder"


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
    sim.boundaries = [(sim.wall, BCs_no_slip_exact_mass)]  # walls + cylinder: one no-slip mask with exact-mass bookkeeping
    H_eff = cfg.ny - 2                             # wall planes half a lattice spacing outside the solid rows
    y_c = (cfg.ny - 1) / 2.0                       # center of the fluid band between the solid rows
    u_max = cfg.force_x * H_eff ** 2 / (8.0 * sim.nu)  # analytic centerline velocity of the unobstructed channel
    u0 = np.zeros((2, cfg.ny, cfg.nx))             # initial velocity field, shape (2, ny, nx)
    u0[0] = u_max * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # parabolic profile: start near the channel steady state
    u0[1] = cfg.seed * u_max * np.sin(2.0 * np.pi * x / cfg.nx)  # deterministic seed: a mirror-symmetric grid (odd ny) would never shed
    sim.initialize(cfg.rho, u0)                    # f = equilibrium(rho, u0)
    return sim


def diagnostics(sim):
    """Mass, max |u|, mean u_x (fluid nodes only) and the wake-centerline probe u_y."""
    rho, u, u_max, mean_ux = sim.flow_observables()  # scalars exclude the solid mask (walls + cylinder)
    probe_uy = float(u[1, int(0.5 * sim.ny), int(0.75 * sim.nx)])  # u_y at the wake centerline probe (x = 3/4 nx, mid-height)
    return {"mass": float(rho.sum()), "u_max": u_max, "mean_ux": mean_ux, "probe_uy": probe_uy}


def snapshot(sim):
    """Velocity and vorticity fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    _, u = macroscopic_observables(sim.f)
    return {"velocity": u, "vorticity": vorticity(u)}


def finalize(sim, history, snapshots, cfg, outdir):
    """Estimate Re and the Strouhal number from the probe trace and save field PNGs."""
    from .. import plotting

    D = 2.0 * cfg.radius                                   # cylinder diameter in lattice units
    developed = history[len(history) // 2:]                 # developed window: the wake needs time to reach the street
    U = float(np.mean([row["mean_ux"] for row in developed]))  # developed mean through-flow velocity
    Re = U * D / sim.nu                                     # cylinder Reynolds number
    even = [(row["step"], row["probe_uy"]) for row in developed
            if row["step"] % cfg.log_every == 0 and row["step"] > 0]  # evenly spaced probe samples
    crossings = sum(1 for (_, a), (_, b) in zip(even, even[1:]) if a * b < 0.0)  # zero crossings of the probe trace
    span = even[-1][0] - even[0][0] if len(even) > 1 else 0  # sampled time span in steps
    f = crossings / 2.0 / span if span > 0 else 0.0         # shedding frequency, cycles per step
    St = f * D / U if U > 0.0 else 0.0                      # Strouhal number
    print(f"Re = U*D/nu = {Re:.1f} (U = {U:.6f}, D = {D:.0f}, nu = {sim.nu:.4f}); "
          f"shedding f = {f:.3e} per step, St = f*D/U = {St:.3f} "
          f"(St = 0 means sub-critical: raise force_x or lower tau)")  # the measurement of this case
    omega_lim = max(float(np.max(np.abs(snapshots["vorticity"][i])))
                    for i in range(len(snapshots["step"])))  # shared +/- limit for frame comparability
    for idx, step in enumerate(snapshots["step"]):           # cell-colored fields per snapshot
        for name, field, label, cmap, vlim in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r", omega_lim),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm", None),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm", None),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"cyl_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap, vlim=vlim)
    plotting.save_history(history, ["probe_uy", "mean_ux"],
                          os.path.join(outdir, "cylinder_probe.png"),
                          "Cylinder wake: probe u_y and mean u_x")  # the oscillation trace is the shedding evidence
    print(f"saved 3 cell-colored field PNGs for each of {len(snapshots['step'])} snapshots "
          f"and cylinder_probe.png in {outdir}")
