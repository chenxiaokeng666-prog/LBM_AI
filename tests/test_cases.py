"""Smoke tests: every registered case builds and runs a tiny configuration via run_case."""

import os

import numpy as np
import pytest

from lbm_ai.cases import CASES
from lbm_ai.runner import run_case

SMOKE_EXTRA = {"cylinder": {"radius": 2.0}}  # per-case overrides: the tiny smoke grid cannot hold the default cylinder radius


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_smoke_run(name, tmp_path):
    """Each registered case runs a tiny configuration: history is recorded, the final
    state is finite, and fluid-only mass is conserved."""
    case = CASES[name]
    cfg = case.Config(nx=16, ny=16, steps=20, log_every=10, outdir=str(tmp_path / name),
                      **SMOKE_EXTRA.get(name, {}))  # the cylinder case gets a radius that fits the tiny grid
    sim, history, snapshots = run_case(case, cfg)
    assert history  # non-empty: step 0 is always logged
    assert np.isfinite(sim.f).all()
    # Fluid-only mass is the conserved bookkeeping quantity, the same the diagnostics
    # report: solid nodes carry non-physical parked populations, excluded by design
    # (D2). Global mass is asserted nowhere.
    mass0, mass1 = history[0]["mass"], history[-1]["mass"]  # fluid-only mass at step 0 and the final step
    if not getattr(case, "OPEN_BOUNDARY", False):  # open-boundary cases exchange mass with the reservoir
        assert abs(mass1 - mass0) < 1e-9 * mass0


@pytest.mark.parametrize("driver,outflow", [("force", "pressure"),
                                            ("pressure", "pressure"),
                                            ("velocity", "pressure"),
                                            ("velocity", "convective"),
                                            ("velocity", "zero_gradient")])
def test_poiseuille_modes(driver, outflow, tmp_path):
    """Every poiseuille driver/outlet combination runs; only the closed force-driven
    channel (periodic in x, no edge BCs) conserves fluid-only mass."""
    case = CASES["poiseuille"]
    cfg = case.Config(nx=16, ny=16, steps=20, log_every=10,
                      driver=driver, outflow=outflow,
                      outdir=str(tmp_path / f"poiseuille_{driver}_{outflow}"))
    sim, history, snapshots = run_case(case, cfg)
    assert history  # non-empty: step 0 is always logged
    assert np.isfinite(sim.f).all()
    if driver == "force":  # pressure and velocity drivers exchange mass with the reservoir
        # fluid-only mass (the diagnostics' conserved quantity) at step 0 and the final step
        mass0, mass1 = history[0]["mass"], history[-1]["mass"]
        assert abs(mass1 - mass0) < 1e-9 * mass0


@pytest.mark.parametrize("kwargs", [{"driver": "bogus"},
                                     {"driver": "velocity", "outflow": "bogus"}])
def test_poiseuille_mode_validation(kwargs):
    """Unknown driver or outlet names are rejected at Config construction."""
    case = CASES["poiseuille"]
    with pytest.raises(ValueError):
        case.Config(nx=16, ny=16, steps=20, log_every=10, outdir="outputs/unused", **kwargs)


def test_poiseuille_pressure_analytic(tmp_path):
    """The pressure-driven channel reaches the analytic steady parabola: the
    developed centerline matches u_max = delta_rho*H_eff^2/(24*rho*nu*L) with
    H_eff = ny - 2 and L = nx - 3, and the Zou-He pressure closure's
    zero-tangential-velocity contract keeps u_y negligible. A real physics check
    beyond the smoke test: the faulty opposite-pair diagonal closure missed the
    analytic value by ~7% and left max |u_y| ~ 1e-2."""
    case = CASES["poiseuille"]
    cfg = case.Config(nx=32, ny=16, steps=15000, log_every=1000,
                      driver="pressure", rho_in=1.005, rho_out=0.995,
                      outdir=str(tmp_path / "poiseuille_pressure"))
    sim, history, snapshots = run_case(case, cfg)
    rho, u, u_max, mean_ux = sim.flow_observables()
    H_eff = cfg.ny - 2  # wall planes half a lattice spacing outside the solid rows
    L = cfg.nx - 3  # spacing between the two boundary columns
    u_analytic = (cfg.rho_in - cfg.rho_out) * H_eff ** 2 / (24.0 * cfg.rho * sim.nu * L)
    assert abs(u_max - u_analytic) / u_analytic < 0.02  # steady state within 2%
    fluid = np.ones((cfg.ny, cfg.nx), dtype=bool)
    for mask, _ in sim.boundaries:  # union of all boundary masks = the solid nodes
        fluid &= ~mask
    assert np.max(np.abs(u[1][fluid])) < 1e-3  # tangential velocity stays negligible


def test_runner_aborts_on_non_finite_populations(tmp_path):
    """run_case raises RuntimeError when populations contain NaN or inf at a logging step."""
    from dataclasses import dataclass

    @dataclass
    class _Cfg:
        steps: int = 4
        log_every: int = 2
        outdir: str = ""

    class _BadSim:
        def __init__(self, bad_val):
            self.f = np.ones((9, 4, 4), dtype=float)
            self.solid = np.zeros((4, 4), dtype=bool)
            self._bad_val = bad_val
            self._n = 0

        def step(self):
            self._n += 1
            if self._n == 2:
                self.f[0, 1, 1] = self._bad_val

    for bad_val in (np.nan, np.inf):
        class _Case:
            Config = _Cfg

            @staticmethod
            def build(cfg):
                return _BadSim(bad_val)

            @staticmethod
            def diagnostics(sim):
                return {"mass": float(np.sum(sim.f))}

        with pytest.raises(RuntimeError, match="non-finite populations"):
            run_case(_Case, _Cfg(outdir=str(tmp_path / f"bad_{bad_val}")))


def test_runner_aborts_on_non_positive_density(tmp_path):
    """run_case raises RuntimeError when fluid density drops to <= 0 at a logging step."""
    from dataclasses import dataclass

    @dataclass
    class _Cfg:
        steps: int = 4
        log_every: int = 2
        outdir: str = ""

    class _NegRhoSim:
        def __init__(self):
            self.f = np.ones((9, 4, 4), dtype=float)
            self.solid = np.zeros((4, 4), dtype=bool)
            self._n = 0

        def step(self):
            self._n += 1
            if self._n == 2:
                self.f[:, 2, 2] = -0.1

    class _Case:
        Config = _Cfg

        @staticmethod
        def build(cfg):
            return _NegRhoSim()

        @staticmethod
        def diagnostics(sim):
            return {"mass": float(np.sum(sim.f))}

    with pytest.raises(RuntimeError, match="non-positive fluid density"):
        run_case(_Case, _Cfg(outdir=str(tmp_path / "neg_rho")))


def test_turbulence_initial_velocity_peak_speed():
    from lbm_ai.cases import turbulence

    u = turbulence.initial_velocity(32, 32, u0=0.05, k_cut=3.0, seed=48)
    peak_speed = float(np.hypot(u[0], u[1]).max())
    assert np.isclose(peak_speed, 0.05)


def test_turbulence_finalize_passes_shared_vlims(monkeypatch, tmp_path):
    from lbm_ai import plotting
    from lbm_ai.cases import turbulence

    calls = {}

    def fake_heatmap(field, path, title, label, cmap="viridis", vlim=None):
        calls[os.path.basename(path)] = vlim

    monkeypatch.setattr(plotting, "save_heatmap", fake_heatmap)
    monkeypatch.setattr(plotting, "save_history", lambda *args, **kwargs: None)

    vort = np.array([[[0.0, 2.0], [-1.0, 0.5]], [[0.0, -3.5], [1.0, 0.0]]])
    ow = np.array([[[0.0, -4.0], [1.5, 0.0]], [[0.0, 2.0], [-0.5, 0.0]]])
    vel = np.zeros((2, 2, 2, 2))
    zero = np.zeros((2, 2, 2))
    snapshots = {
        "step": np.array([0, 10]),
        "vorticity": vort,
        "okubo_weiss": ow,
        "speed": zero,
        "enstrophy_density": zero,
        "non_equilibrium": zero,
        "velocity": vel,
    }
    turbulence.finalize(None, [], snapshots, turbulence.Config(), str(tmp_path))
    assert calls["turb_vorticity_0.png"] == 3.5
    assert calls["turb_vorticity_10.png"] == 3.5
    assert calls["turb_okubo_weiss_0.png"] == 4.0
    assert calls["turb_okubo_weiss_10.png"] == 4.0
