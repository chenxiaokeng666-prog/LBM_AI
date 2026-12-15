# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and no-slip / free-slip boundary conditions as
reusable building blocks, plus a small case-based runner so every scenario
is one interchangeable module driven by a single CLI.

## Physics conventions

- D2Q9 lattice: 9 velocities `c` (rest, 4 cardinals, 4 diagonals), weights
  `w = [4/9, 1/9 x4, 1/36 x4]`, lattice sound speed `c_s^2 = 1/3`.
- Lattice units: `dx = dt = 1`.
- Collision: BGK, `f <- f - (f - f_eq)/tau`, kinematic viscosity
  `nu = (tau - 0.5)/3` (requires `tau > 0.5`).
- Equilibrium: `f_eq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)`.
- Populations `f` are stored with shape `(9, ny, nx)`.

### Forcing scheme

A constant body force `F` is applied through the shifted equilibrium velocity
`u_eq = u + tau*F/rho` inside `collision_operator_BGK(f, tau, force=F)`. This
scheme is **first-order accurate in F**; it is applied at the fluid nodes
(solid nodes are not collided, see below). Each step adds momentum `F` per
fluid node, giving the expected parabolic Poiseuille profile in a steady
channel.

### Wall-location convention

Boundary conditions act **after streaming, on the fluid nodes adjacent to the
solid masks**: each scheme reconstructs the populations that streamed in from
inside the solid (which are garbage under the periodic `np.roll` streaming).
Solid nodes are not collided, so their populations never contaminate the fluid.

No-slip is genuine link-wise **half-way bounce-back**: a population leaving a
fluid node toward the wall returns to the same node with the opposite direction
one step later, so the effective wall planes sit half a lattice spacing
outside the solid rows (y = 0.5 and y = ny - 1.5 for full solid rows), and the
effective channel height is `H_eff = ny - 2`. The analytic centerline velocity
used by the poiseuille case is therefore `u_max = F * H_eff^2 / (8 * nu)` with
`H_eff = ny - 2`. Because the boundary hook now reconstructs populations at
fluid boundary nodes from the pre-streaming state, the framework is ready for
further link-wise schemes (Zou-He velocity/pressure boundaries, non-equilibrium
extrapolation, interpolated bounce-back for curved walls) as future work.

Free-slip is half-way **specular reflection** on the same fluid boundary
nodes: the normal velocity component reverses, the tangential component is
preserved, so diagonal populations return to the neighbouring node shifted
along the wall (axis-aligned walls only; non-axis-aligned masks raise
`ValueError`).

## Layout

```
LBM_AI/
├── README.md                  # this file
├── LICENSE                    # MIT
├── .gitignore                 # ignores outputs/ and Python artifacts
├── .github/workflows/tests.yml # CI: pytest on Python 3.11/3.12/3.13
├── run.py                     # thin wrapper: from lbm_ai.cli import main; main()
├── pyproject.toml             # lbm-ai package, python >=3.10, dep numpy, extra "plot", script lbm-run
├── requirements.txt           # NumPy only (matplotlib is the optional "plot" extra)
├── conftest.py                # makes the repo root importable for pytest
├── lbm_ai/
│   ├── __init__.py            # re-exports Simulation, core/boundary helpers, __version__
│   ├── core.py                # D2Q9 constants (c, w, opp) + equilibrium, collision, streaming, observables
│   ├── lattices.py            # Lattice bundle + D2Q9 instance; D3Q19 goes here later
│   ├── boundaries.py          # post-streaming BCs_no_slip / BCs_free_slip on boolean masks, BCs_check_mask
│   ├── simulation.py          # Simulation: step() = collide -> stream -> boundaries
│   ├── runner.py              # THE one main loop: run_case() + history + snapshots + output writing
│   ├── plotting.py            # generic plot helpers, lazy matplotlib (Agg)
│   ├── cli.py                 # argparse + --set overrides + CASES registry dispatch
│   └── cases/
│       ├── __init__.py        # CASES registry dict
│       ├── base.py            # CaseConfig base dataclass (steps, log_every, outdir, plot)
│       ├── poiseuille.py      # channel Poiseuille case
│       ├── cylinder.py        # periodic forced channel with a circular obstacle: Kármán vortex street
│       ├── kelvin_helmholtz.py # periodic Kelvin-Helmholtz case
│       ├── taylor_green.py    # periodic decaying Taylor-Green vortex case
│       └── turbulence.py      # periodic turbulence experiment
├── tests/                     # pytest suite (CI: .github/workflows/tests.yml)
└── outputs/                   # gitignored; one timestamped dir per run
```

- `lbm_ai/lattices.py` — defines the `Lattice` bundle and `D2Q9`; every core
  operator accepts `lattice=` with D2Q9 as the default.
- `lbm_ai/core.py` — D2Q9 constants (`c`, `w`, `opp`), `equilibrium()`,
  `collision_operator_BGK()` (the single collision path, with optional
  forcing), `streaming_operator()` (via `np.roll`),
  `macroscopic_observables()` -> `rho, u`.
- `lbm_ai/boundaries.py` — boundary conditions acting **after streaming, on the
  fluid nodes adjacent to the boolean solid masks**, reconstructing the
  populations that streamed in from inside the solid; the call signature is
  `bc(f, f_post, mask)` with `f` the post-streaming state and `f_post` the
  post-collision, pre-streaming state:
  - `BCs_no_slip(f, f_post, mask)` — half-way bounce-back: a population sent
    toward the wall returns to the same node with the opposite direction,
  - `BCs_free_slip(f, f_post, mask)` — half-way specular reflection (normal
    velocity component reverses, tangential is preserved, so diagonal
    populations arrive from the neighbour shifted along the wall); the mask
    must be axis-aligned; the wall normal is inferred from it and a
    non-axis-aligned mask raises `ValueError`.
  - `BCs_check_mask(f, mask)` — validates the mask shape against `f`,
    raising `ValueError` on mismatch.
  - Periodic wrap-around in the streaming direction is already implied by
    `np.roll` and needs no explicit hook.
- `lbm_ai/simulation.py` — `Simulation(nx, ny, tau, rho=1.0, force=None)`
  holding `f`; `boundaries` is a list of `(mask, bc)` pairs applied in order
  after streaming (default `[(sim.wall, BCs_no_slip)]`);
  `initialize(rho, u)` sets `f = equilibrium(rho, u)`;
  `step()` = collide -> stream -> boundaries, with collision and forcing
  skipped at the solid nodes (the union of all boundary masks); `run(n_steps)`;
  `flow_observables()` -> `(rho, u, u_max, mean_ux)`, where `rho` and `u` are
  the full fields but the scalar diagnostics `u_max` and `mean_ux` are computed
  over the fluid nodes only, excluding the solid nodes of all boundary masks
  (which carry non-physical boundary populations); `nu` property with
  `nu = (tau - 0.5)/3`. The constructor validates positive grid sizes,
  `tau > 0.5`, `rho > 0`, and the force shape `(2, ny, nx)`, and initializes
  `f = equilibrium(rho, 0)`.
- `lbm_ai/runner.py` — the single main loop: `run_case(case, cfg)` builds the
  simulation via `case.build(cfg)`, steps it, logs `case.diagnostics(sim)`
  every `cfg.log_every` steps, captures `case.snapshot(sim)` at step 0, every
  `cfg.snapshot_every` steps and the final step, and writes
  `<outdir>/<YYYYmmdd-HHMMSS>/{history.csv, config.json, final.npz,
  snapshots.npz}` (plus PNGs via `case.finalize` when `--plot` is given).
- `lbm_ai/cases/` — one module per scenario. A case provides `Config` (a
  `CaseConfig` dataclass), `build(cfg) -> Simulation`,
  `diagnostics(sim) -> dict`, and optionally `snapshot(sim)` and
  `finalize(sim, history, snapshots, cfg, outdir)`. Cases contain no time
  loop, no argparse and no matplotlib boilerplate.
- `lbm_ai/cli.py` — `python run.py <case> [--set KEY=VALUE ...] [--plot]`;
  also `python -m lbm_ai.cli ...` and the installed `lbm-run ...` script.
- `tests/` — pytest suite run in CI by `.github/workflows/tests.yml`.

## Run

```
pip install -r requirements.txt
python run.py poiseuille                 # channel Poiseuille demo
python run.py cylinder                  # Kármán vortex street behind a cylinder demo
python run.py kelvin_helmholtz           # periodic Kelvin-Helmholtz demo
python run.py taylor_green              # periodic decaying Taylor-Green vortex demo
python run.py poiseuille --set steps=2000 --set nx=32 --set ny=16
python run.py kelvin_helmholtz --set u0=0.06 --plot
```

Every run writes its outputs to a fresh timestamped directory under
`outputs/<case>/<YYYYmmdd-HHMMSS>/`. `pip install -e .` additionally provides
the `lbm-run` console script (equivalent to `python run.py`).

## Add a new case

1. Copy `lbm_ai/cases/poiseuille.py` to `lbm_ai/cases/my_case.py`, subclass
   `CaseConfig` for your `Config`, and fill in `build(cfg)`,
   `diagnostics(sim)`, and optionally `snapshot(sim)` (fields captured at
   step 0, every `snapshot_every`, and the final step) and
   `finalize(sim, history, snapshots, cfg, outdir)` (plots/summary, only run
   with `--plot`, using the helpers in `lbm_ai/plotting.py`).
2. Register the module in `lbm_ai/cases/__init__.py`:
   `CASES = {"poiseuille": poiseuille, "kelvin_helmholtz": kelvin_helmholtz, "my_case": my_case}`.
3. It is immediately runnable and configurable —
   `python run.py my_case --set steps=100 --plot` — and automatically
   smoke-tested by `tests/test_cases.py`, which runs every registered case.

## Tests

```
pip install pytest
python -m pytest -q
```

The suite covers particle (mass) conservation over many steps (for `rho = 1.0`
and `rho = 1.2`), the boundary conditions (half-way bounce-back
reconstruction at the boundary fluid nodes, half-way specular reflection on
axis-aligned walls, mask-shape and non-axis-aligned `ValueError`s), the
Kelvin-Helmholtz case (initial condition, mass conservation, instability
growth, snapshot cadence), and a smoke run of every registered case through
`run_case`.

CI runs the suite on Python 3.11/3.12/3.13 with a pinned NumPy.

## Plots

`--plot` on any case is the only part that needs matplotlib — an optional
dependency (`pip install -e .[plot]` or `pip install matplotlib`), not part
of the runtime dependencies (`requirements.txt` stays NumPy-only). Plots are
saved with the headless Agg backend into the run's `outputs/` directory:

```
python run.py poiseuille --plot          # cell-colored flow/density fields + velocity_profile PNG
python run.py kelvin_helmholtz --plot    # kh_{vorticity,velocity_x,velocity_y}_<step>.png + kh_energy.png
```

The Poiseuille `velocity_profile.png` shows the fluid rows only (the solid
wall rows carry non-physical populations, not fluid state); the flow/density
heatmaps show the full domain including the walls.

## Demo: channel Poiseuille

`python run.py poiseuille` runs channel Poiseuille flow: `nx=64`, `ny=32`,
`tau=0.8` (so `nu = (0.8 - 0.5)/3 = 0.1`), `rho=1.0`, periodic in x,
no-slip at the top/bottom walls (boolean mask rows, half-way bounce-back),
constant body force `F_x = 1e-5` per node, for `N = 5000` steps, initialized
at the analytic profile with the effective height `H_eff = ny - 2`. Each run
prints one `step / mass / u_max / mean_ux` row every 500 steps and writes
`outputs/poiseuille/<timestamp>/{history.csv, config.json, final.npz}`.
`mass` is the conserved total over the whole grid (including the solid wall
rows), while `u_max` and `mean_ux` — printed and in the `history.csv` columns —
exclude the solid wall rows, whose populations are boundary garbage rather
than fluid state.

Real output of the default run (head/tail):

```
step=0.000000e+00  mass=2.048000e+03  u_max=1.123750e-02  mean_ux=7.504167e-03
step=5.000000e+02  mass=2.048000e+03  u_max=1.123052e-02  mean_ux=7.495562e-03
...
step=5.000000e+03  mass=2.048000e+03  u_max=1.122603e-02  mean_ux=7.492687e-03
```

Total mass is conserved exactly, and the steady profile is parabolic with the
analytic centerline `u_max = F H_eff^2/(8 nu)`, `H_eff = ny - 2` (see the
Wall-location convention above): `1e-5 * 30^2 / (8 * 0.1) = 0.011250`, within
0.2% of the measured `0.011226` (the small deficit is discrete sampling of
the parabola vertex at half-integer row positions); `--plot` prints this
comparison and saves the profile with the analytic parabola
`u_analytic(y) = u_max * (1 - ((y - y_c)/(H_eff/2))^2)` overlaid as a dashed
reference (computed from the case constants only, not fitted to the data).

To run the channel with free-slip top/bottom walls instead, change the
boundaries in the case (or in your own script):

```python
from lbm_ai.boundaries import BCs_free_slip
sim.boundaries = [(sim.wall, BCs_free_slip)]
```

## Demo: flow past a cylinder

`python run.py cylinder` runs flow past a circular cylinder: the Poiseuille
pattern (a force-driven channel, periodic in x, no-slip top/bottom walls)
with a circular no-slip obstacle of `radius` centered at `(nx/4, ny/2)`
merged into the wall mask, initialized at the analytic parabolic profile of
the unobstructed channel plus a deterministic 1% `u_y` symmetry-breaking
seed (without it, a mirror-symmetric grid — odd `ny` — would never shed;
shedding is now grid-parity independent) so the wake develops on an advective
time scale. Defaults: `nx=512`, `ny=128`, `tau=0.53` (so `nu = 0.01`),
`force_x=2.5e-7` (so `u_max ~ 0.05`, Ma ~ 0.09), `radius=10` (blockage
~ 16%), for 20000 steps. Above the critical Reynolds number the wake sheds a
Kármán vortex street of alternating vortices. The run logs
`mass / u_max / mean_ux / probe_uy` every 100 steps, where `probe_uy` is the
transverse velocity at the wake centerline probe `(x, y) = (3/4 nx, ny/2)`:
its oscillation is the shedding evidence.

```
python run.py cylinder
python run.py cylinder --plot   # also saves cell-colored vorticity/u_x/u_y snapshots + cylinder_probe.png
```

With `--plot`, the run prints the estimated `Re = U*D/nu` and
`St = f*D/U` (shedding frequency `f` from zero crossings of the probe trace
in the developed second half of the history, `U` the developed mean
through-flow velocity) — with the defaults `Re ~ 50-60` and
`St ~ 0.1-0.2` (the St estimate requires a developed wake: the shedding
period is T ~ 3000-3500 steps on the defaults, so 20000 steps covers only a
few periods) — and saves vorticity/u_x/u_y snapshots plus
`cylinder_probe.png`. Caveats: the boolean mask makes a staircase cylinder,
the periodic channel lets the wake wrap into the upstream flow, and the
shared periodic vorticity is qualitative at the wall-adjacent rows. If
`St = 0`, the flow is sub-critical: raise `force_x` or lower `tau`.

## Demo: Kelvin-Helmholtz

`python run.py kelvin_helmholtz` runs a 2D Kelvin-Helmholtz instability in a
fully periodic box (no walls, no body force): two counter-flowing smooth streams
`u_x(y) = u0*tanh(ny/(2*pi*delta) * sin(2*pi*y/ny))` with shear-layer half-width
`delta = 4.0` (flat ±u0 plateaus, layers at `y = ny/2` and across the periodic
`y` wrap), plus a small seed perturbation `u_y(x) = amplitude * sin(4*pi*x/nx)`
at the most amplified wavelength (mode `m = 2`), with `nx=ny=128`, `tau=0.502`,
`u0=0.05`, `amplitude=5e-4`, for 3000 steps. It prints mass
(conserved), kinetic energy, enstrophy, max |u| and max |u_y| every 500 steps,
and stores velocity/vorticity snapshots at step 0, every 500 steps, and the
final step.

```
python run.py kelvin_helmholtz
python run.py kelvin_helmholtz --plot   # also saves cell-colored field PNGs per snapshot + kh_energy.png
```

Field plots color each grid cell directly; profile and history plots remain line plots.

## Demo: decaying Taylor-Green vortex

`python run.py taylor_green` runs the decaying Taylor-Green vortex, the analytic
validation case, in a fully periodic box (no walls, no body force). The
single-cell initial condition is
`u_x = u0*cos(2*pi*x/nx)*sin(2*pi*y/ny)`,
`u_y = -u0*sin(2*pi*x/nx)*cos(2*pi*y/ny)`, with defaults `nx=ny=64`, `tau=0.8`
(so `nu = 0.1`), `u0=0.05`, for 2000 steps. It is an exact Navier-Stokes
solution that decays without changing shape:
`u(t) = u(0)*exp(-nu*(k_x^2 + k_y^2)*t)` and therefore
`ke(t) = ke(0)*exp(-2*nu*(k_x^2 + k_y^2)*t)`. The run prints the analytic KE
decay rate `2*nu*(k_x^2 + k_y^2)` against the rate fitted from the logged
history; they agree within a few percent (the residual is the finite-Mach,
finite-tau BGK bulk-viscosity error), exactly like the Poiseuille case compares
`u_max` against the analytic parabola.

```
python run.py taylor_green
python run.py taylor_green --plot   # also saves cell-colored vorticity/u_x/u_y snapshots + tg_energy.png
```

With `--plot`, `tg_{vorticity,velocity_x,velocity_y}_<step>.png` field snapshots
are saved per snapshot, plus `tg_energy.png` with the analytic exponential
overlaid on the measured KE history.

## License

MIT (see `LICENSE`).
