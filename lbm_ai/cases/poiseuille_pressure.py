"""Case: pressure-driven channel flow (Zou-He pressure inlet/outlet in x, no-slip
top/bottom walls, no body force; driving is purely by the pressure BCs)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_no_slip, BCs_pressure_zou_he
from ..simulation import Simulation
from .base import CaseConfig

OPEN_BOUNDARY = True  # Zou-He open inlet/outlet exchange mass with the reservoir: mass is not conserved


@dataclass
class Config(CaseConfig):
    nx: int = 64
    ny: int = 32
    tau: float = 0.9          # nu = 0.1333: moderate tau, Zou-He loses stability at small tau
    rho: float = 1.0
    rho_in: float = 1.005     # left pressure BC
    rho_out: float = 0.995    # right pressure BC, rho_out < rho_in drives the flow
    steps: int = 20000        # viscous relaxation across the channel takes ~H_eff^2/nu ~ 7000 steps
    log_every: int = 1000
    outdir: str = "outputs/poiseuille_pressure"


def build(cfg):
    """Build the pressure-driven channel at rest, with Zou-He pressure strips at both x-edges."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)  # f starts at rest at uniform rho
    sim.wall[0, :] = True                          # no-slip bottom wall
    sim.wall[-1, :] = True                         # no-slip top wall
    mask_in = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the left edge
    mask_in[:, 0] = True                           # flush with column 0
    mask_out = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the right edge
    mask_out[:, -1] = True                         # flush with column nx-1
    # walls listed before the Zou-He entries so corner nodes inherit the Zou-He reconstruction
    sim.boundaries = [(sim.wall, BCs_no_slip),
                      (mask_in, BCs_pressure_zou_he(cfg.rho_in)),
                      (mask_out, BCs_pressure_zou_he(cfg.rho_out))]
    return sim


def diagnostics(sim):
    """Mass, max |u| and mean u_x of the current state."""
    rho, u, u_max, mean_ux = sim.flow_observables()
    return {"mass": float(rho.sum()), "u_max": u_max, "mean_ux": mean_ux}


def finalize(sim, history, snapshots, cfg, outdir):
    """Compare against the analytic pressure-driven centerline velocity and save field/profile
    PNGs; the profile is plotted over the fluid rows only (solid rows carry non-physical
    populations, not fluid state)."""
    from .. import plotting

    rho, u, u_max, mean_ux = sim.flow_observables()
    H_eff = cfg.ny - 2                         # wall planes half a lattice spacing outside the solid rows
    L = cfg.nx - 3                             # distance between the two boundary columns
    delta_rho = cfg.rho_in - cfg.rho_out       # density drop across the channel
    u_analytic = delta_rho * H_eff ** 2 / (24.0 * cfg.rho * sim.nu * L)  # pressure-driven Poiseuille u_max
    print(f"analytic centerline u_max = delta_rho*H_eff^2/(24*rho*nu*L) = {u_analytic:.6f} "
          f"(measured {u_max:.6f}, H_eff = {H_eff}, L = {L}, nu = {sim.nu:.6f})")
    speed = np.sqrt(np.sum(u * u, axis=0))
    plotting.save_heatmap(speed, os.path.join(outdir, "flow_contour.png"),
                          "Velocity magnitude, full domain", "|u|")
    plotting.save_heatmap(rho, os.path.join(outdir, "density_contour.png"),
                          "Density, full domain", "rho", cmap="plasma")
    y = np.arange(cfg.ny)                           # channel rows 0..ny-1 (same grid as the profile)
    y_c = (cfg.ny - 1) / 2.0                         # center of the fluid band between the solid rows
    u_analytic_y = u_analytic * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # analytic parabola from the constants only
    x_col = cfg.nx // 2                              # plotted column
    fluid_rows = ~sim.wall[:, x_col]                 # fluid rows in that column
    plotting.save_profile(np.arange(cfg.ny)[fluid_rows], u[0, :, x_col][fluid_rows],
                          os.path.join(outdir, "velocity_profile.png"),
                          "Centerline velocity u_x(y), fluid rows", "u_x", "y",
                          ref_x=u_analytic_y[fluid_rows], ref_label=f"analytic delta_rho*H_eff^2/(24*rho*nu*L), H_eff = {H_eff}, L = {L}")  # overlay the analytic fit on the same rows
    print(f"saved flow_contour.png, density_contour.png, velocity_profile.png in {outdir}")
