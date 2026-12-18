"""Case: Kármán vortex street behind a cylinder in an open channel: Zou-He uniform
velocity inlet on the left, selectable convective/zero-gradient outflow on the
right, free-slip top/bottom walls, circular no-slip obstacle. Staircase cylinder;
Re ~ 60 is above the shedding onset (~47)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import (BCs_free_slip, BCs_no_slip, BCs_outflow_convective,
                          BCs_outflow_zero_gradient, BCs_velocity_zou_he)
from ..core import macroscopic_observables
from ..simulation import Simulation
from .base import CaseConfig
from .fields import vorticity  # used by snapshot

OPEN_BOUNDARY = True  # Zou-He inlet and open outlet exchange mass with the reservoir: mass is not conserved

OUTFLOWS = {"convective": BCs_outflow_convective,  # scheme name -> zero-arg factory returning the bc
            "zero_gradient": lambda: BCs_outflow_zero_gradient}  # plain function wrapped as a factory


@dataclass
class Config(CaseConfig):
    nx: int = 200
    ny: int = 64
    tau: float = 0.6              # nu = 0.0333; Re = u*D/nu ~ 60 with u = 0.1, D = 20
    rho: float = 1.0
    u_in: float = 0.1             # uniform inlet velocity (Ma ~ 0.17, low-Mach)
    radius: float = 10.0         # cylinder radius; D = 20
    seed: float = 0.01           # symmetry-breaking u_y seed amplitude, fraction of u_in
    outflow: str = "convective"  # outlet scheme: "convective" (default, adaptive U_c) or "zero_gradient"
    steps: int = 20000
    log_every: int = 10           # samples the probe ~140x per shedding period (T ~ 1400 steps)
    snapshot_every: int = 4000
    outdir: str = "outputs/cylinder_wake"


def build(cfg):
    """Build the open channel with the cylinder at rest plus a seed, inlet and outlet strips."""
    if cfg.outflow not in OUTFLOWS:                    # reject unknown scheme names early
        raise ValueError(f"outflow must be one of {sorted(OUTFLOWS)}, got {cfg.outflow!r}")
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)  # f starts at rest at uniform rho
    sim.wall[0, :] = True                          # free-slip bottom wall row
    sim.wall[-1, :] = True                         # free-slip top wall row
    x = np.arange(cfg.nx)[None, :]                 # (1, nx) column indices
    y = np.arange(cfg.ny)[:, None]                 # (ny, 1) row indices
    cx, cy = cfg.nx // 4, cfg.ny // 2              # cylinder center: a quarter into the domain, mid-height
    cylinder = (x - cx) ** 2 + (y - cy) ** 2 < cfg.radius ** 2  # boolean disk mask (staircase)
    mask_in = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the left edge
    mask_in[:, 0] = True                           # flush with column 0
    mask_out = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the right edge
    mask_out[:, -1] = True                         # flush with column nx-1
    # walls first, then cylinder, then inlet, then outlet: corners inherit the last BC applied
    sim.boundaries = [(sim.wall, BCs_free_slip),
                      (cylinder, BCs_no_slip),
                      (mask_in, BCs_velocity_zou_he((cfg.u_in, np.zeros(cfg.ny)))),
                      (mask_out, OUTFLOWS[cfg.outflow]())]
    u0 = np.zeros((2, cfg.ny, cfg.nx))             # initial velocity field, shape (2, ny, nx)
    u0[0] = cfg.u_in                                 # uniform inlet velocity everywhere
    u0[1] = cfg.seed * cfg.u_in * np.sin(2.0 * np.pi * x / cfg.nx)  # deterministic seed: a mirror-symmetric grid would never shed
    sim.initialize(cfg.rho, u0)                    # f = equilibrium(rho, u0)
    sim.probe = probe(cfg)                         # downstream probe node (row, column), read by diagnostics
    return sim


def probe(cfg):
    """Probe node downstream of the cylinder: (cx + 4R, mid-height), clamped inside the domain."""
    cx, cy = cfg.nx // 4, cfg.ny // 2              # same cylinder center as build
    return cy, min(cx + int(4 * cfg.radius), cfg.nx - 2)  # (row, column) of the probe, clamped to the fluid


def diagnostics(sim):
    """Mass, max |u|, mean u_x (fluid nodes only) and u_y at the downstream probe."""
    rho, u, u_max, mean_ux = sim.flow_observables()  # scalars exclude all solid masks
    py, px = sim.probe                              # probe row/column stored by build
    probe_uy = float(u[1, py, px])                 # u_y at the probe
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
    py, px = probe(cfg)                                    # probe row/column
    even = [(row["step"], row["probe_uy"]) for row in developed
            if row["step"] % cfg.log_every == 0 and row["step"] > 0]  # evenly spaced probe samples
    crossings = sum(1 for (_, a), (_, b) in zip(even, even[1:]) if a * b < 0.0)  # zero crossings of the probe trace
    span = even[-1][0] - even[0][0] if len(even) > 1 else 0  # sampled time span in steps
    f = crossings / 2.0 / span if span > 0 else 0.0         # shedding frequency, cycles per step
    St = f * D / U if U > 0.0 else 0.0                      # Strouhal number
    St_corr = 0.212 * (1.0 - 21.2 / Re) if Re > 21.2 else 0.0  # empirical correlation for a circular cylinder
    print(f"outflow = {cfg.outflow}: Re = U*D/nu = {Re:.1f} (U = {U:.6f}, D = {D:.0f}, nu = {sim.nu:.4f}); "
          f"shedding f = {f:.3e} per step, St = f*D/U = {St:.3f} "
          f"(empirical 0.212*(1-21.2/Re) = {St_corr:.3f}; St = 0 means sub-critical)")  # the measurement of this case
    omega_lim = max(float(np.max(np.abs(snapshots["vorticity"][i])))
                    for i in range(len(snapshots["step"])))  # shared +/- limit for frame comparability
    for idx, step in enumerate(snapshots["step"]):           # cell-colored fields per snapshot
        for name, field, label, cmap, vlim in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r", omega_lim),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm", None),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm", None),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"wake_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap, vlim=vlim)
    plotting.save_history(history, ["probe_uy", "mean_ux"],
                          os.path.join(outdir, "wake_probe.png"),
                          "Cylinder wake: probe u_y and mean u_x")  # the oscillation trace is the shedding evidence
    print(f"saved 3 cell-colored field PNGs for each of {len(snapshots['step'])} snapshots "
          f"and wake_probe.png in {outdir}")
