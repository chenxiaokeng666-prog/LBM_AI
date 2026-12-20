"""Case: decaying 2D turbulence in a fully periodic box (no walls, no force). A band-limited random-phase velocity field seeds the inverse cascade: small vortices merge into larger coherent vortices. Goal: nice plots of turbulent flow, with a Kolmogorov-like energy spectrum."""

import os  # path joins for output filenames
from dataclasses import dataclass  # Config is a dataclass

import numpy as np  # FFT-based spectral initial condition

from ..boundaries import BCs_periodic  # explicit periodic boundary hook
from ..core import equilibrium, macroscopic_observables  # f_eq and rho, u from f
from ..simulation import Simulation  # sim object built in build()
from .base import CaseConfig  # shared run-control fields
from .fields import okubo_weiss, periodic_diagnostics as diagnostics, vorticity  # shared periodic-field physics

@dataclass
class Config(CaseConfig):
    nx: int = 512
    ny: int = 512
    tau: float = 0.51               # nu = (tau-0.5)/3 = 0.00333; plain BGK needs tau >=~ 0.53
    rho: float = 1.0
    u0: float = 0.05                # peak speed; Mach ~ 0.087 < 0.1
    k_cut: float = 3.0              # seed eddies ~ nx/k_cut cells wide
    seed: int = 48                  # RNG seed for reproducible figures
    steps: int = 200000
    log_every: int = 2000            # ~ one large-eddy turnover T ~ (nx/k_cut)/u0 ~ 850 steps
    snapshot_every: int = 2000
    outdir: str = "outputs/turbulence_test"


def initial_velocity(nx, ny, u0, k_cut, seed):
    """Divergence-free band-limited random velocity from a Fourier streamfunction.

    Real white noise is band-limited in integer mode numbers and turned into a
    divergence-free field by taking the curl of the streamfunction in Fourier
    space, seeding many uncorrelated eddies of diameter ~ nx / k_cut cells.
    """
    rng = np.random.default_rng(seed)                      # fixed seed -> reproducible runs
    mx = np.fft.fftfreq(nx) * nx                           # integer mode numbers along x
    my = np.fft.fftfreq(ny) * ny                           # integer mode numbers along y
    m = np.hypot(my[:, None], mx[None, :])                 # |mode| grid, shape (ny, nx)
    psi_hat = np.fft.fft2(rng.standard_normal((ny, nx)))   # random-phase spectrum of real noise
    psi_hat *= np.exp(-(m / k_cut) ** 4)                   # band-limit energy to modes ~< k_cut
    psi_hat[0, 0] = 0.0                                    # remove the mean-flow mode
    kx = 2.0 * np.pi * np.fft.fftfreq(nx)                  # angular wavenumbers along x
    ky = 2.0 * np.pi * np.fft.fftfreq(ny)                  # angular wavenumbers along y
    kxg, kyg = np.meshgrid(kx, ky)                         # angular wavenumber grid
    u = np.empty((2, ny, nx))                               # velocity array, shape (2, ny, nx)
    u[0] = np.fft.ifft2(1j * kyg * psi_hat).real           # u_x = d(psi)/dy, exact in Fourier space
    u[1] = np.fft.ifft2(-1j * kxg * psi_hat).real          # u_y = -d(psi)/dx, exact in Fourier space
    return u * (u0 / np.hypot(u[0], u[1]).max())           # rescale so the peak speed is u0

def build(cfg):
    """Build the fully periodic box initialized with a band-limited random velocity field."""
    sim = Simulation(cfg.nx, cfg.ny, cfg.tau, rho=cfg.rho)
    sim.boundaries = [(np.zeros((cfg.ny, cfg.nx), dtype=bool), BCs_periodic)]  # fully periodic: one explicit periodic hook
    sim.initialize(cfg.rho, initial_velocity(cfg.nx, cfg.ny, cfg.u0, cfg.k_cut, cfg.seed))
    return sim


def snapshot(sim):
    """Velocity, vorticity, Okubo-Weiss, speed, enstrophy density and
    non-equilibrium fields, captured by the runner at step 0, every
    cfg.snapshot_every steps, and the final step."""
    rho, u = macroscopic_observables(sim.f)                       # rho now needed too
    omega = vorticity(u)                                          # vorticity
    speed = np.hypot(u[0], u[1])                                 # |u| field
    f_eq = equilibrium(rho, u)                                   # local equilibrium
    noneq = np.sqrt(np.sum((sim.f - f_eq) ** 2, axis=0))         # ||f - f_eq||_2 over 9 pops
    return {
        "velocity": u,                                           # unchanged
        "vorticity": omega,                                      # unchanged
        "okubo_weiss": okubo_weiss(u),                           # W = s^2 - omega^2
        "speed": speed,                                          # peak speeds decay with the flow
        "enstrophy_density": 0.5 * omega ** 2,                   # local enstrophy per cell
        "non_equilibrium": noneq,                                # zero at step 0 by construction
    }


def finalize(sim, history, snapshots, cfg, outdir):
    """Save cell-colored vorticity/Okubo-Weiss/speed/enstrophy-density/non-equilibrium/
    u_x/u_y PNGs plus the KE/enstrophy history plot; vorticity and Okubo-Weiss use
    symmetric color limits shared across all snapshots for frame comparability."""
    from .. import plotting

    steps = snapshots["step"]
    omega_lim = max(np.max(np.abs(snapshots["vorticity"][idx])) for idx in range(len(steps)))  # shared +/- limit for omega
    ow_lim = max(np.max(np.abs(snapshots["okubo_weiss"][idx])) for idx in range(len(steps)))     # shared +/- limit for W
    for idx, step in enumerate(steps):
        for name, field, label, cmap, vlim in (
            ("vorticity", snapshots["vorticity"][idx], "omega", "RdBu_r", omega_lim),
            ("okubo_weiss", snapshots["okubo_weiss"][idx], "W = s^2 - omega^2", "RdBu_r", ow_lim),
            ("speed", snapshots["speed"][idx], "|u|", "viridis", None),
            ("enstrophy_density", snapshots["enstrophy_density"][idx], "0.5*omega^2", "inferno", None),
            ("non_equilibrium", snapshots["non_equilibrium"][idx], "|f - f_eq|", "plasma", None),
            ("velocity_x", snapshots["velocity"][idx][0], "u_x", "coolwarm", None),
            ("velocity_y", snapshots["velocity"][idx][1], "u_y", "coolwarm", None),
        ):
            plotting.save_heatmap(field, os.path.join(outdir, f"turb_{name}_{step}.png"),
                                  f"{label} at step {step}", label, cmap=cmap, vlim=vlim)
    plotting.save_history(history, ["ke", "enstrophy"],
                          os.path.join(outdir, "turb_energy.png"),
                          "Decaying 2D turbulence")
    print(f"saved 7 cell-colored field PNGs (vorticity, okubo_weiss, speed, enstrophy_density, "
          f"non_equilibrium, velocity_x, velocity_y) for each of {len(steps)} snapshots "
          f"(steps {', '.join(str(int(s)) for s in steps)}) and turb_energy.png in {outdir}")
