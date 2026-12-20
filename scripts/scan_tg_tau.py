"""Scan the taylor_green case over tau: measured vs analytic KE decay rate, plus a plot.

Requires the optional ``plot`` dependency (``matplotlib``).
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: save the plot to a file
import matplotlib.pyplot as plt

from lbm_ai.cases import taylor_green
from lbm_ai.cases.fields import periodic_diagnostics

TAUS = [0.505, 0.5059, 0.5069, 0.5081, 0.51, 0.513, 0.515, 0.518,
        0.521, 0.525, 0.53, 0.54, 0.55, 0.564, 0.575, 0.6, 0.62,
        0.64, 0.7, 0.73, 0.8, 0.9, 1, 1.2, 1.32, 1.5, 2, 2.32, 3]  # tau > 0.5 keeps nu > 0
STEPS, PROBE_EVERY = 2000, 100  # short runs; ke is sampled every 100 steps


def scan_one(tau):
    """Run one short Taylor-Green sim at this tau; return (nu, analytic rate, fitted rate)."""
    cfg = taylor_green.Config(nx=64, ny=64, tau=tau, u0=0.05,
                              steps=STEPS, log_every=PROBE_EVERY, outdir="outputs/scan_tg")
    sim = taylor_green.build(cfg)  # periodic box initialized with the TG vortex
    steps, ke = [0], [periodic_diagnostics(sim)["ke"]]  # ke at step 0
    for step in range(1, STEPS + 1):
        sim.step()
        if step % PROBE_EVERY == 0:
            steps.append(step)  # sampled step
            ke.append(periodic_diagnostics(sim)["ke"])  # measured KE
    fitted = np.polyfit(steps, np.log(ke), 1)[0]  # measured decay rate: slope of log(KE)
    return sim.nu, taylor_green.ke_decay_rate(cfg, sim), -fitted  # both rates positive


def main():
    results = [scan_one(tau) for tau in TAUS]  # (nu, analytic, fitted) per tau
    nu = np.array([r[0] for r in results])
    analytic = np.array([r[1] for r in results])
    fitted = np.array([r[2] for r in results])
    rel_err = (fitted - analytic) / analytic  # signed relative error of the measured rate

    print(f"{'tau':>5} {'nu':>7} {'analytic':>11} {'fitted':>11} {'rel. error':>11}")
    for tau, n, a, f, e in zip(TAUS, nu, analytic, fitted, rel_err):
        print(f"{tau:5.2f} {n:7.4f} {a:11.4e} {f:11.4e} {e:+11.2%}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(nu, analytic, "o--", label="analytic 2*nu*(kx^2+ky^2)")
    ax1.plot(nu, fitted, "s-", label="fitted from KE history")
    ax1.set(xlabel="nu", ylabel="KE decay rate per step", title="Taylor-Green decay rate vs nu")
    ax1.legend()
    ax1.grid(True)
    ax2.plot(nu, 100 * rel_err, "o-")
    ax2.set(xlabel="nu", ylabel="relative error (%)", title="Measured-rate error vs nu (tau scan)")
    ax2.grid(True)
    fig.tight_layout()
    os.makedirs("outputs/scan_tg", exist_ok=True)
    fig.savefig("outputs/scan_tg/tau_scan.png", dpi=150)
    print("saved outputs/scan_tg/tau_scan.png")


if __name__ == "__main__":
    main()
