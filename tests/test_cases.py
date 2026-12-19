"""Smoke tests: every registered case builds and runs a tiny configuration via run_case."""

import numpy as np
import pytest

from lbm_ai.cases import CASES
from lbm_ai.core import macroscopic_observables
from lbm_ai.runner import run_case


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_smoke_run(name, tmp_path):
    """Each registered case runs a tiny configuration: history is recorded, the final
    state is finite, and mass is conserved."""
    case = CASES[name]
    cfg = case.Config(nx=16, ny=16, steps=20, log_every=10, outdir=str(tmp_path / name))
    sim = case.build(cfg)
    mass0 = float(macroscopic_observables(sim.f)[0].sum())
    sim, history, snapshots = run_case(case, cfg)
    assert history  # non-empty: step 0 is always logged
    assert not np.isnan(sim.f).any()
    mass1 = float(macroscopic_observables(sim.f)[0].sum())
    if not getattr(case, "OPEN_BOUNDARY", False):  # open-boundary cases exchange mass with the reservoir
        assert abs(mass1 - mass0) < 1e-9 * mass0


@pytest.mark.parametrize("driver,outflow", [("force", "pressure"),
                                            ("pressure", "pressure"),
                                            ("velocity", "pressure"),
                                            ("velocity", "convective"),
                                            ("velocity", "zero_gradient")])
def test_poiseuille_modes(driver, outflow, tmp_path):
    """Every poiseuille driver/outlet combination runs; only the closed force-driven
    channel (periodic in x, no edge BCs) conserves mass."""
    case = CASES["poiseuille"]
    cfg = case.Config(nx=16, ny=16, steps=20, log_every=10,
                      driver=driver, outflow=outflow,
                      outdir=str(tmp_path / f"poiseuille_{driver}_{outflow}"))
    sim = case.build(cfg)
    mass0 = float(macroscopic_observables(sim.f)[0].sum())
    sim, history, snapshots = run_case(case, cfg)
    assert history  # non-empty: step 0 is always logged
    assert not np.isnan(sim.f).any()
    if driver == "force":  # pressure and velocity drivers exchange mass with the reservoir
        mass1 = float(macroscopic_observables(sim.f)[0].sum())
        assert abs(mass1 - mass0) < 1e-9 * mass0


@pytest.mark.parametrize("kwargs", [{"driver": "bogus"},
                                     {"driver": "velocity", "outflow": "bogus"}])
def test_poiseuille_mode_validation(kwargs):
    """Unknown driver or outlet names are rejected at Config construction."""
    case = CASES["poiseuille"]
    with pytest.raises(ValueError):
        case.Config(nx=16, ny=16, steps=20, log_every=10, outdir="outputs/unused", **kwargs)
