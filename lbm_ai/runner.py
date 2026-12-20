"""Runner: executes a case module end-to-end and writes history, config, and
snapshots to a fresh timestamped output directory."""
import csv
import json
import os
import time

import numpy as np

from .cases.base import validate_case  # early case-contract check


def _format_log_value(value):
    """Format a logged history value: integers as plain integers, floats in
    scientific notation, anything else via str()."""
    if isinstance(value, (float, np.floating)):
        return f"{value:.6e}"
    if isinstance(value, (int, np.integer)):  # bool is an int subclass, falls through to str()
        return str(value)
    return str(value)


def _unique_outdir(base):
    outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S"))
    suffix = 1
    while os.path.exists(outdir):
        outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S") + f"-{suffix}")
        suffix += 1
    os.makedirs(outdir)
    return outdir


def _check_divergence(sim, step):
    """Abort early if populations become non-finite or fluid density goes non-positive."""
    if not np.isfinite(sim.f).all():
        raise RuntimeError(f"Simulation diverged at step {step}: non-finite populations in f")
    rho = np.sum(sim.f, axis=0)
    solid = getattr(sim, "solid", None)
    fluid_rho = rho[~solid] if solid is not None else rho
    if fluid_rho.size > 0 and not np.all(fluid_rho > 0.0):
        min_rho = float(np.min(fluid_rho))
        raise RuntimeError(
            f"Simulation diverged at step {step}: non-positive fluid density (min rho={min_rho:.6e})"
        )


def run_case(case, cfg):
    """Build the simulation from a case module, run cfg.steps, record diagnostics
    and snapshots, write outputs. Returns (sim, history, snapshots)."""
    validate_case(case)                                  # fail fast on a module that is not a case
    sim = case.build(cfg)
    outdir = _unique_outdir(cfg.outdir)
    snapshot_every = getattr(cfg, "snapshot_every", None)
    history, snapshots = [], {"step": []}
    for step in range(0, cfg.steps + 1):
        if step > 0:
            sim.step()                                # collide -> revert solids -> stream -> boundaries
        if step == 0 or step % cfg.log_every == 0 or step == cfg.steps:
            _check_divergence(sim, step)
            row = {"step": step, **case.diagnostics(sim)}
            history.append(row)
            print("  ".join(f"{k}={_format_log_value(v)}" for k, v in row.items()))
        if hasattr(case, "snapshot") and (step == 0 or step == cfg.steps
                                          or (snapshot_every and step % snapshot_every == 0)):
            snapshots["step"].append(step)
            for name, arr in case.snapshot(sim).items():
                snapshots.setdefault(name, []).append(np.asarray(arr))
    with open(os.path.join(outdir, "history.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=history[0].keys())  # column order: step first, then the diagnostics names
        writer.writeheader()                                # header row from the first logged row's keys, as documented
        writer.writerows(history)                           # one data row per logged step
    with open(os.path.join(outdir, "config.json"), "w") as fh:
        json.dump(vars(cfg), fh, indent=2, default=str)
    np.savez(os.path.join(outdir, "final.npz"), f=sim.f)
    if snapshots["step"]:
        np.savez(os.path.join(outdir, "snapshots.npz"),
                 **{k: np.stack(v) for k, v in snapshots.items()})
    if getattr(cfg, "plot", False) and hasattr(case, "finalize"):
        case.finalize(sim, history, snapshots, cfg, outdir)
    print(f"outputs written to {outdir}")
    return sim, history, snapshots
