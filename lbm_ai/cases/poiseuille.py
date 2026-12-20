"""Case: 2D channel Poiseuille flow with a selectable driving mechanism.

driver="force" (default): periodic in x, no-slip top/bottom, uniform body force,
initialized at the analytic profile (closed box, mass conserved).
driver="pressure": Zou-He pressure inlet (rho_in) and outlet (rho_out) in x,
no-slip top/bottom, no body force, starts at rest.
driver="velocity": Zou-He parabolic velocity inlet on the left, no body force,
starts at rest; the right outlet scheme is selected by outflow:
"pressure" (default), "convective" or "zero_gradient".
"""

import os
from dataclasses import dataclass

import numpy as np

from ..boundaries import (BCs_no_slip, BCs_no_slip_exact_mass, BCs_outflow_convective,
                          BCs_outflow_zero_gradient, BCs_pressure_zou_he, BCs_periodic,
                          BCs_velocity_zou_he)
from ..simulation import Simulation
from .base import CaseConfig

DRIVERS = {"force", "pressure", "velocity"}  # valid driving mechanisms
OUTFLOWS = {"pressure": lambda cfg: BCs_pressure_zou_he(cfg.rho_out),  # Zou-He pressure outlet
            "convective": lambda cfg: BCs_outflow_convective(),       # du/dt + U_c*du/dx = 0 outlet
            "zero_gradient": lambda cfg: BCs_outflow_zero_gradient}   # plain function, wrapped for uniformity


@dataclass
class Config(CaseConfig):
    nx: int = 64
    ny: int = 32
    tau: float = 0.9           # nu = 0.1333: moderate tau, Zou-He loses stability at small tau
    rho: float = 1.0
    driver: str = "force"      # "force" (periodic, body force), "pressure" or "velocity"
    force_x: float = 1e-5     # driver="force": uniform body force in x; u_max ~ 0.0084, Ma ~ 0.015
    rho_in: float | None = None    # driver="pressure": left pressure BC (defaults to 1.005)
    rho_out: float | None = None   # driver="pressure": right pressure BC (defaults to 0.995);
                                   # driver="velocity" + outflow="pressure": outlet pressure (defaults to 1.0)
    u_max: float = 0.05       # driver="velocity": peak of the prescribed parabolic inlet profile (Ma ~ 0.09)
    outflow: str = "pressure"  # driver="velocity" outlet scheme: "pressure", "convective" or "zero_gradient"
    steps: int = 20000        # viscous relaxation across the channel takes ~H_eff^2/nu ~ 7000 steps
    log_every: int = 1000
    outdir: str = "outputs/poiseuille"

    def __post_init__(self):
        super().__post_init__()
        if self.driver not in DRIVERS:  # reject unknown driver names early
            raise ValueError(f"driver must be one of {sorted(DRIVERS)}, got {self.driver!r}")
        if self.driver == "velocity" and self.outflow not in OUTFLOWS:  # ...and unknown outlet schemes
            raise ValueError(f"outflow must be one of {sorted(OUTFLOWS)}, got {self.outflow!r}")
        if self.driver == "pressure":  # per-driver defaults for the pressure BCs
            if self.rho_in is None:
                self.rho_in = 1.005
            if self.rho_out is None:
                self.rho_out = 0.995
        if self.driver == "velocity" and self.outflow == "pressure" and self.rho_out is None:
            self.rho_out = 1.0


def parabola(cfg, u_peak):
    """Parabolic u_x(y) with peak u_peak over the channel rows, zero at the
    half-way wall planes (H_eff = ny - 2 convention)."""
    y = np.arange(cfg.ny)                             # channel rows 0..ny-1
    y_c = (cfg.ny - 1) / 2.0                           # center of the fluid band between the solid rows
    H_eff = cfg.ny - 2                                 # wall planes half a lattice spacing outside the solid rows
    return u_peak * (1.0 - ((y - y_c) / (H_eff / 2.0)) ** 2)  # profile, length ny


def inlet_profile(cfg):
    """Prescribed parabolic u_x(y) inlet profile with peak u_max."""
    return parabola(cfg, cfg.u_max)


def build(cfg):
    """Build the channel for the selected driver; the force driver starts at the
    analytic profile, the pressure and velocity drivers start at rest."""
    force = None                                 # body force field, only used by the force driver
    if cfg.driver == "force":
        force = np.zeros((2, cfg.ny, cfg.nx))    # shape (2, ny, nx)
        force[0] = cfg.force_x                    # uniform body force in x
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho, force=force)  # f starts at rest at uniform rho
    sim.wall[0, :] = True                          # no-slip bottom wall
    sim.wall[-1, :] = True                         # no-slip top wall
    if cfg.driver == "force":                      # periodic in x: walls are the only boundary
        u_max = cfg.force_x * (cfg.ny - 2) ** 2 / (8.0 * sim.nu)  # analytic centerline velocity for H_eff
        u0 = np.zeros((2, cfg.ny, cfg.nx))         # initial velocity field, shape (2, ny, nx)
        u0[0] = parabola(cfg, u_max)[:, None]       # start near the steady state, broadcast over x
        sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic), (sim.wall, BCs_no_slip_exact_mass)]  # periodic hook first: its refill reproduces the old wrapped streaming, then the exact-mass wall overwrites its targets
        sim.initialize(cfg.rho, u0)                 # f = equilibrium(rho, u0)
        return sim
    mask_in = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the left edge
    mask_in[:, 0] = True                           # flush with column 0
    mask_out = np.zeros((cfg.ny, cfg.nx), dtype=bool)  # one-node solid strip on the right edge
    mask_out[:, -1] = True                         # flush with column nx-1
    if cfg.driver == "pressure":
        bc_in = BCs_pressure_zou_he(cfg.rho_in)    # pressure inlet at rho_in
        bc_out = BCs_pressure_zou_he(cfg.rho_out)   # pressure outlet at rho_out
    else:  # velocity
        bc_in = BCs_velocity_zou_he((inlet_profile(cfg), np.zeros(cfg.ny)))  # parabolic u_x(y), u_y = 0
        bc_out = OUTFLOWS[cfg.outflow](cfg)        # selected outlet scheme
    # walls listed before the edge entries so corner nodes inherit the edge reconstruction
    sim.boundaries = [(sim.wall, BCs_no_slip), (mask_in, bc_in), (mask_out, bc_out)]
    return sim


def diagnostics(sim):
    """Fluid-only mass, max |u| and mean u_x of the current state."""
    rho, u, u_max, mean_ux = sim.flow_observables()
    return {"mass": float(rho[~sim.solid].sum()), "u_max": u_max, "mean_ux": mean_ux}  # fluid-only mass


def finalize(sim, history, snapshots, cfg, outdir):
    """Check the steady centerline velocity against the analytic (force and
    pressure drivers) or prescribed (velocity driver) value and save field/profile
    PNGs; the profile is plotted over the fluid rows only (the solid wall rows
    carry non-physical populations, not fluid state)."""
    from .. import plotting

    rho, u, u_max, mean_ux = sim.flow_observables()
    H_eff = cfg.ny - 2                             # wall planes half a lattice spacing outside the solid rows
    x_col = cfg.nx // 2                            # column used for the centerline check and profile
    if cfg.driver == "force":
        u_analytic = cfg.force_x * H_eff ** 2 / (8.0 * sim.nu)  # analytic centerline velocity for H_eff
        ref = parabola(cfg, u_analytic)             # analytic parabola from the constants only
        ref_label = f"analytic F*H_eff^2/(8*nu), H_eff = {H_eff}"
        print(f"analytic centerline u_max = F*H_eff^2/(8*nu) = {u_analytic:.6f} "
              f"(measured {u_max:.6f}, H_eff = {H_eff}, nu = {sim.nu:.6f})")
    elif cfg.driver == "pressure":
        L = cfg.nx - 3                             # distance between the two boundary columns
        delta_rho = cfg.rho_in - cfg.rho_out       # density drop across the channel
        u_analytic = delta_rho * H_eff ** 2 / (24.0 * cfg.rho * sim.nu * L)  # pressure-driven centerline u_max
        ref = parabola(cfg, u_analytic)
        ref_label = f"analytic delta_rho*H_eff^2/(24*rho*nu*L), H_eff = {H_eff}, L = {L}"
        print(f"analytic centerline u_max = delta_rho*H_eff^2/(24*rho*nu*L) = {u_analytic:.6f} "
              f"(measured {u_max:.6f}, H_eff = {H_eff}, L = {L}, nu = {sim.nu:.6f})")
    else:  # velocity
        u_center = u[0, (cfg.ny - 1) // 2, x_col]    # measured centerline u_x
        ref = inlet_profile(cfg)                   # prescribed inlet parabola
        ref_label = f"prescribed parabola, u_max = {cfg.u_max}"
        print(f"outflow = {cfg.outflow}: prescribed centerline u_max = {cfg.u_max:.6f} "
              f"(measured centerline u_x = {u_center:.6f}, max |u| = {u_max:.6f}, mean u_x = {mean_ux:.6f})")
    speed = np.sqrt(np.sum(u * u, axis=0))
    plotting.save_heatmap(speed, os.path.join(outdir, "flow_contour.png"),
                          "Velocity magnitude, full domain", "|u|")
    plotting.save_heatmap(rho, os.path.join(outdir, "density_contour.png"),
                          "Density, full domain", "rho", cmap="plasma")
    fluid_rows = ~sim.wall[:, x_col]                 # fluid rows in that column
    plotting.save_profile(u[0, :, x_col][fluid_rows], np.arange(cfg.ny)[fluid_rows],
                          os.path.join(outdir, "velocity_profile.png"),
                          "Centerline velocity u_x(y), fluid rows", "u_x", "y",
                          ref_y=ref[fluid_rows], ref_label=ref_label)  # overlay the reference on the same rows
    print(f"saved flow_contour.png, density_contour.png, velocity_profile.png in {outdir}")
