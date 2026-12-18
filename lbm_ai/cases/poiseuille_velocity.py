"""Case: velocity-driven channel flow (Zou-He parabolic velocity inlet on the left,
Zou-He pressure outlet on the right, no-slip top/bottom walls, no body force)."""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import BCs_no_slip, BCs_pressure_zou_he, BCs_velocity_zou_he
from ..simulation import Simulation
from .base import CaseConfig

OPEN_BOUNDARY = True  # Zou-He open inlet/outlet exchange mass with the reservoir: mass is not conserved


@dataclass
class Config(CaseConfig):
    nx: int = 64
    ny: int = 32
    tau: float = 0.9          # nu = 0.1333: moderate tau, Zou-He loses stability at small tau
    rho: float = 1.0
    u_max: float = 0.05       # peak of the prescribed parabolic inlet profile (Ma ~ 0.09, low-Mach)
    rho_out: float = 1.0      # right pressure BC
    steps: int = 20000        # viscous relaxation across the channel takes ~H_eff^2/nu ~ 7000 steps
    log_every: int = 1000
    outdir: str = "outputs/poiseuille_velocity"


def inlet_profile(cfg):
    """Prescribed parabolic u_x(y) inlet profile with peak u_max, using the same effective
    channel height convention as the poiseuille case (zero at the half-way wall planes)."""
    y = np.arange(cfg.ny)                             # channel rows 0..ny-1
    y_c = (cfg.ny - 1) / 2.0                           # center of the fluid band between the solid rows
    H_eff = cfg.ny - 2                                 # wall planes half a lattice spacing outside the solid rows
    return cfg.u_max * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # parabolic profile, length ny


def build(cfg):
    """Build the velocity-driven channel at rest, with a Zou-He velocity inlet and a
    Zou-He pressure outlet."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)  # f starts at rest at uniform rho
    sim.wall[0, :] = True                          # no-slip bottom wall
    sim.wall[-1, :] = True                         # no-slip top wall
    mask_in = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the left edge
    mask_in[:, 0] = True                           # flush with column 0
    mask_out = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the right edge
    mask_out[:, -1] = True                         # flush with column nx-1
    u_in = inlet_profile(cfg)                     # parabolic u_x(y), length ny
    # walls listed before the Zou-He entries so corner nodes inherit the Zou-He reconstruction
    sim.boundaries = [(sim.wall, BCs_no_slip),
                      (mask_in, BCs_velocity_zou_he((u_in, np.zeros(cfg.ny)))),
                      (mask_out, BCs_pressure_zou_he(cfg.rho_out))]
    return sim


def diagnostics(sim):
    """Mass, max |u| and mean u_x of the current state."""
    rho, u, u_max, mean_ux = sim.flow_observables()
    return {"mass": float(rho.sum()), "u_max": u_max, "mean_ux": mean_ux}


def finalize(sim, history, snapshots, cfg, outdir):
    """Check the centerline velocity against the prescribed u_max and save field/profile
    PNGs; the profile is plotted over the fluid rows only, overlaid with the prescribed
    parabola to verify it stays parabolic."""
    from .. import plotting

    rho, u, u_max, mean_ux = sim.flow_observables()
    H_eff = cfg.ny - 2                         # wall planes half a lattice spacing outside the solid rows
    u_analytic = cfg.u_max                     # prescribed centerline velocity
    x_col = cfg.nx // 2                        # column used for the centerline check
    u_center = u[0, (cfg.ny - 1) // 2, x_col]  # measured centerline u_x
    print(f"prescribed centerline u_max = {u_analytic:.6f} "
          f"(measured centerline u_x = {u_center:.6f}, max |u| = {u_max:.6f}, H_eff = {H_eff})")
    speed = np.sqrt(np.sum(u * u, axis=0))
    plotting.save_heatmap(speed, os.path.join(outdir, "flow_contour.png"),
                          "Velocity magnitude, full domain", "|u|")
    plotting.save_heatmap(rho, os.path.join(outdir, "density_contour.png"),
                          "Density, full domain", "rho", cmap="plasma")
    y = np.arange(cfg.ny)                           # channel rows 0..ny-1 (same grid as the profile)
    u_in = inlet_profile(cfg)                       # prescribed inlet parabola, length ny
    fluid_rows = ~sim.wall[:, x_col]                 # fluid rows in that column
    plotting.save_profile(np.arange(cfg.ny)[fluid_rows], u[0, :, x_col][fluid_rows],
                          os.path.join(outdir, "velocity_profile.png"),
                          "Centerline velocity u_x(y), fluid rows", "u_x", "y",
                          ref_x=u_in[fluid_rows], ref_label=f"prescribed parabola, u_max = {cfg.u_max}")  # overlay the prescribed profile
    print(f"saved flow_contour.png, density_contour.png, velocity_profile.png in {outdir}")
