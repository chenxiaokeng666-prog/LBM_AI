# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and a reusable boundary-condition toolbox — no-slip
(half-way bounce-back), free-slip (half-way specular reflection), an explicit
periodic hook, Zou-He velocity and pressure inlets/outlets, zero-gradient and
convective open outflow — plus a small case-based runner so every scenario is
one interchangeable module driven by a single CLI.

## Goal

LBM_AI is a flexible playground for exploring the lattice Boltzmann method.
At its core is a reusable, minimal set of LBM equations (equilibrium
distribution, collision, streaming, macroscopic observables) that should be
freely combinable with:

- different lattice dimensions (2D or 3D)
- different collision operators (e.g., BGK, MRT)
- different boundary or initial conditions (no-slip, free-slip, periodic,
  body forcing, open velocity/pressure/outflow boundaries)

On top of this foundation, individual flow scenarios are implemented as
interchangeable case modules driven by a single runner and CLI, so new
experiments can be added without touching the core physics.

## Documentation

- [PHYSICS.md](PHYSICS.md) — the theory behind the solver: the lattice
  Boltzmann equation, the D2Q9 lattice, equilibrium and BGK collision,
  streaming, every boundary scheme with its formulas, body forcing, and the
  physics of each case with its analytic validation targets.
- [STRUCTURE.md](STRUCTURE.md) — the code structure: module-by-module
  reference, the simulation step order, the boundary-hook contract, the
  framework conventions, the case/runner/CLI contracts, and the extension
  points.
- [AGENTS.md](AGENTS.md) — instructions for AI coding agents working in
  this repository.

## Install and run

```
pip install -r requirements.txt
python run.py poiseuille                 # channel Poiseuille demo (force-driven, periodic in x)
python run.py poiseuille --set driver=pressure   # pressure-driven channel (Zou-He pressure inlet/outlet)
python run.py poiseuille --set driver=velocity   # velocity-driven channel (Zou-He velocity inlet)
python run.py poiseuille --set driver=velocity --set outflow=zero_gradient   # ... with a selectable open outflow
python run.py cylinder                   # Kármán vortex street behind a cylinder in a forced channel
python run.py cylinder_wake              # Kármán vortex street behind a cylinder in an open channel
python run.py kelvin_helmholtz           # periodic Kelvin-Helmholtz demo
python run.py taylor_green              # periodic decaying Taylor-Green vortex demo
python run.py turbulence                # periodic decaying 2D turbulence demo
python run.py experiment                # playground case for boundary-condition / initial-velocity experiments
python run.py --list                    # list every case with its Config fields and defaults
python run.py poiseuille --set steps=2000 --set nx=32 --set ny=16
python run.py kelvin_helmholtz --set u0=0.06 --plot
```

`python run.py --list` prints every registered case (sorted) and, for each,
its `Config` fields with their type annotations and default values — the
same fields `--set` accepts — then exits; giving neither a case name nor
`--list` is an error.

The case registry is `CASES` in `lbm_ai/cases/__init__.py` (seven registered
cases). Every run writes its outputs to a fresh timestamped directory under
`outputs/<case>/<YYYYmmdd-HHMMSS>/` (a `-1`, `-2`, ... suffix is appended if
the path already exists): `history.csv`, `config.json`, `final.npz`, plus
`snapshots.npz` when the case captured snapshots, plus PNGs via
`case.finalize` when `--plot` is given.

`history.csv` is written with a header row: `csv.DictWriter` takes the first
logged row's keys as the fieldnames and calls `writeheader()`, so the first
line is the column names — `step` first, then the diagnostics names
(`mass`, `u_max`, `mean_ux`, plus case-specific fields such as `probe_uy`) —
followed by one data row per logged step (step 0, every `log_every` steps,
and the final step). Integer values print as plain integers, floats in
scientific notation. Every logged history row is also echoed to stdout as
one `key=value` line (same formatting), and each run ends by printing
`outputs written to <outdir>` so non-`--plot` runs reveal where the files
landed.

`pip install -e .` additionally provides the `lbm-run` console script
(equivalent to `python run.py`); `pip install -e .[plot]` adds the optional
matplotlib dependency.

## Cases

Every case registered in `CASES` (`lbm_ai/cases/__init__.py`) at a glance:

| Case | Driving | Walls | Mass | Validates against |
| --- | --- | --- | --- | --- |
| `poiseuille` | selectable `driver`: `force` (body force, periodic x), `pressure` (Zou-He `rho_in`/`rho_out`), or `velocity` (Zou-He parabolic inlet + selectable outlet: `pressure` / `convective` / `zero_gradient`) | no-slip top/bottom rows | closed for `force`, open otherwise | analytic parabola per driver (`F*H_eff^2/(8*nu)`, `delta_rho*H_eff^2/(24*rho*nu*L)`); `velocity`: developed centerline equals the prescribed inlet parabola |
| `cylinder` | body force, periodic channel | no-slip walls + circular obstacle | closed | `Re` and `St` estimated from the wake-probe `u_y` trace |
| `cylinder_wake` | Zou-He uniform velocity inlet + selectable outflow | free-slip walls + circular obstacle | open | `St` vs empirical `0.212*(1 - 21.2/Re)` |
| `kelvin_helmholtz` | decaying IC, fully periodic | none | closed | qualitative shear-layer roll-up (KE/enstrophy history) |
| `taylor_green` | decaying IC, fully periodic | none | closed | analytic KE decay rate `2*nu*(kx^2 + ky^2)` |
| `turbulence` | decaying IC, fully periodic (FFT streamfunction seed) | none | closed | qualitative inverse cascade into larger vortices |
| `experiment` | playground: uniform stream + sine seed IC, no force | no-slip bottom + free-slip top | closed | none (playground case) |

Mass uses the fluid-only convention: the `mass` diagnostic sums `rho` over
the fluid nodes only (`~solid`), because solid nodes carry non-physical
parked populations. "Closed" cases conserve this fluid-only mass (asserted
to 1e-9 relative in the smoke tests, reading the history's `mass` field);
"open" ones exchange mass with the reservoir through their inlets/outlets,
so it is not conserved there by design. Global (whole-grid) mass is asserted
nowhere. `poiseuille`'s openness depends on `Config.driver` at runtime, so
it sets no `OPEN_BOUNDARY` flag and is instead covered by
`test_poiseuille_modes` in `tests/test_cases.py`, which asserts mass only
for `driver="force"`.

Every case is one module in `lbm_ai/cases/` providing `Config`,
`build(cfg)`, `diagnostics(sim)`, and optionally `snapshot(sim)` /
`finalize(...)`; the time loop lives only in `lbm_ai/runner.py`. The
`## Demo:` sections below cover each case individually.

## Add a new case

1. Copy `lbm_ai/cases/poiseuille.py` to `lbm_ai/cases/my_case.py`, subclass
   `CaseConfig` for your `Config`, and fill in `build(cfg)`,
   `diagnostics(sim)`, and optionally `snapshot(sim)` (fields captured at
   step 0, every `snapshot_every`, and the final step) and
   `finalize(sim, history, snapshots, cfg, outdir)` (plots/summary, only run
   with `--plot`, using the helpers in `lbm_ai/plotting.py`).
2. Register the module in `lbm_ai/cases/__init__.py`: import it alongside
   the existing case modules and add it to the `CASES` dict (all entries,
   not a subset):

   ```python
   from . import (cylinder, cylinder_wake, poiseuille, kelvin_helmholtz,
                  taylor_green, turbulence, experiment, my_case)

   CASES = {"cylinder": cylinder, "cylinder_wake": cylinder_wake,
            "poiseuille": poiseuille, "kelvin_helmholtz": kelvin_helmholtz,
            "taylor_green": taylor_green, "turbulence": turbulence,
            "experiment": experiment, "my_case": my_case}
   ```

3. It is immediately runnable and configurable —
   `python run.py my_case --set steps=100 --plot` — and automatically
   smoke-tested by `tests/test_cases.py`, which runs every registered case.
   The contract is checked early: `run_case` calls `validate_case` before
   building, so a module missing `Config`, `build` or `diagnostics` fails
   with a `TypeError` naming what is missing, and `base.py`'s `Case`
   Protocol documents the same structure for type checkers.
4. Two conventions a new case author must know:
   - If the case has open inlets/outlets, set `OPEN_BOUNDARY = True` in the
     module: this exempts it from the mass-conservation assertion in
     `tests/test_cases.py` (open boundaries exchange mass with the
     reservoir by design). The flag is module-level, so it can only
     express "this case is always open" — it **cannot** represent
     `poiseuille`, whose openness depends on `Config.driver` (`force` is
     closed, `pressure` and `velocity` are open). That case therefore sets
     no flag and is instead covered by `test_poiseuille_modes` in
     `tests/test_cases.py`. If your new case's openness depends on its
     Config the same way, follow that pattern rather than the flag.
   - When a case combines walls with Zou-He/outflow boundaries, list the
     wall entries **before** the open-boundary entries in
     `Simulation.boundaries`, and the `BCs_periodic` entry (all-`False`
     mask) **first**, so shared corner nodes inherit the open-boundary
     reconstruction and wall hooks overwrite the periodic refills at their
     targets (the last BC applied wins).

## Plots

`--plot` on any case is the only part that needs matplotlib — an optional
dependency (`pip install -e .[plot]` or `pip install matplotlib`), not part
of the runtime dependencies (`requirements.txt` stays NumPy-only). Plots are
saved with the headless Agg backend into the run's `outputs/` directory, all
at a uniform `dpi=450`:

```
python run.py poiseuille --plot          # cell-colored flow/density fields + velocity_profile PNG
python run.py kelvin_helmholtz --plot    # kh_{vorticity,velocity_x,velocity_y}_<step>.png + kh_energy.png
```

Per-case `--plot` outputs:

- `poiseuille` (every driver/outlet combination): `flow_contour.png`,
  `density_contour.png`, `velocity_profile.png` (fluid rows only, reference
  parabola overlaid).
- `cylinder`: `cyl_{vorticity,velocity_x,velocity_y}_<step>.png` per
  snapshot plus `cylinder_probe.png` (probe `u_y` trace).
- `cylinder_wake`: `wake_{vorticity,velocity_x,velocity_y}_<step>.png` per
  snapshot plus `wake_probe.png`.
- `kelvin_helmholtz`: `kh_{vorticity,velocity_x,velocity_y}_<step>.png` per
  snapshot plus `kh_energy.png`.
- `taylor_green`: `tg_{vorticity,velocity_x,velocity_y}_<step>.png` per
  snapshot plus `tg_energy.png` (analytic exponential overlaid).
- `turbulence`: seven field PNGs per snapshot
  (`turb_{vorticity,okubo_weiss,speed,enstrophy_density,non_equilibrium,velocity_x,velocity_y}_<step>.png`)
  plus `turb_energy.png`.
- `experiment`: the same seven-field snapshots and history plot as the
  turbulence case (`turb_*` PNGs plus `turb_energy.png`).

The Poiseuille `velocity_profile.png` shows the fluid rows only (the solid
wall rows carry non-physical populations, not fluid state); the flow/density
heatmaps show the full domain including the walls.

## Tests

```
pip install pytest
python -m pytest -q
```

The suite covers:

- `tests/test_lbm.py` — fluid-only mass conservation over many steps in a
  forced channel, and an exact `equilibrium` / `macroscopic_observables`
  round trip on random fields.
- `tests/test_boundaries.py` — wrap-aware no-slip reconstruction including
  corner bounce-back through the periodic wrap, free-slip on axis-aligned
  walls (both y-normal and x-normal), the mask-shape and
  non-axis-aligned-mask `ValueError`s, the Zou-He velocity and pressure
  moment identities on synthetic non-equilibrium fields (both sides: the
  velocity BC reproduces the prescribed `(u_x, u_y)` exactly, the pressure
  BC the prescribed `rho` and the zero-tangential-velocity contract
  `u_y = 0` exactly), an overlapping-masks union-isolation test (hooks
  write only union-fluid nodes, so no hook can corrupt another hook's
  solids, with a fluid-mass secondary check), and a mixed no-slip/free-slip
  periodic-x wall regression test.
- `tests/test_periodic.py` — bitwise equivalence of the plain-shift
  streaming + `BCs_periodic` refill against the old `np.roll` streaming on
  fully periodic grids, wrap mass conservation, and the first-step
  edge-coverage `ValueError`s.
- `tests/test_cases.py` — a parametrized smoke run of **every registered
  case** through `run_case` (tiny grid, few steps): history recorded, final
  state finite, fluid-only mass conserved to 1e-9 relative, read from the
  history's `mass` field (skipped for cases whose module sets
  `OPEN_BOUNDARY = True`); `cylinder` and `cylinder_wake` smoke at an
  explicit small radius; a `driver` x `outflow` matrix for `poiseuille`
  (`test_poiseuille_modes`, asserting mass only for `driver="force"`);
  driver/outlet name validation (`ValueError` at `Config` construction);
  and `test_poiseuille_pressure_analytic` (the pressure-driven channel
  reaches the analytic steady parabola
  `u_max = delta_rho*H_eff^2/(24*rho*nu*L)` within 2%, with negligible
  fluid `|u_y|`).
- `tests/test_plotting.py` — a `save_heatmap` PNG smoke test, skipped when
  matplotlib is not installed.

CI (`.github/workflows/tests.yml`) runs the suite on Python 3.10/3.11/3.12/
3.13 with a pinned NumPy (`numpy==2.2.6`, no matplotlib), plus one
`pytest-plot` job on 3.12 that installs matplotlib so
`tests/test_plotting.py` executes, followed by a tiny `--plot` run of
`experiment` through the CLI that checks PNGs are written.

## Demo: channel Poiseuille (poiseuille)

`python run.py poiseuille` runs channel Poiseuille flow with a selectable
driving mechanism via `--set driver=...`. All modes share no-slip top/bottom
walls (boolean mask rows, half-way bounce-back) and a moderate tau, because
Zou-He loses stability at small tau (`nu = (tau - 0.5)/3 = 0.1333` on the
defaults). Each run writes `history.csv`, `config.json` and `final.npz` to
its timestamped output directory.
`mass` is the **fluid-only** mass (`rho` summed over the fluid nodes,
excluding the solid wall rows, whose populations are non-physical boundary
values), and `u_max` and `mean_ux` — printed and in the `history.csv`
columns — exclude the solid nodes for the same reason. All defaults live in
`Config` in `lbm_ai/cases/poiseuille.py` (the source of truth); override any
of them with `--set KEY=VALUE`.

### driver=force

Periodic in x, a constant body force `force_x` per node, initialized
at the analytic profile with the effective height `H_eff = ny - 2`.

```
python run.py poiseuille
python run.py poiseuille --plot   # prints the analytic comparison, saves flow_contour.png, density_contour.png, velocity_profile.png
```

Real output of the default run (head/tail):

```
step=0  mass=1.920000e+03  u_max=8.428125e-03  mean_ux=5.628125e-03
...
step=20000  mass=1.920000e+03  u_max=8.421750e-03  mean_ux=5.621750e-03
```

Fluid-only mass drifts by only ~1e-12 relative over the default run (the
`mass` column stays 1.920000e+03 to print precision — floating-point
round-off, not exact conservation; global mass would include the solid
rows' parked values and is asserted nowhere), and the steady profile is
parabolic with the analytic centerline
`u_max = F H_eff^2/(8 nu)`, `H_eff = ny - 2`:
on the defaults the analytic `0.0084375` sits within 0.2% of the measured
`0.0084218` (the small deficit is discrete sampling of the parabola vertex
at half-integer row positions); `--plot` prints this comparison and saves
the profile with the analytic parabola
`u_analytic(y) = u_max * (1 - ((y - y_c)/(H_eff/2))^2)` overlaid as a dashed
reference (computed from the case constants only, not fitted to the data).

To run the channel with free-slip top/bottom walls instead, change the
boundaries in the case (or in your own script):

```python
from lbm_ai.boundaries import BCs_free_slip
sim.boundaries = [(sim.wall, BCs_free_slip)]
```

### driver=pressure

Driven purely by Zou-He pressure boundaries — no body force: a pressure
inlet `rho_in` on the left, a pressure outlet `rho_out` on
the right. The pressure boundaries enforce the zero-tangential-velocity
contract `u_y = 0` at the boundary columns. The steady centerline matches
the analytic `u_max = delta_rho * H_eff^2 / (24*rho*nu*L)` with
`H_eff = ny - 2` and `L = nx - 3` (the spacing between the two boundary
columns): on the defaults the measured `0.046065` sits ~0.1% below the
analytic `0.046107` (finite-Mach/finite-tau residual), with fluid
`|u_y| < 3e-6`; `--plot` prints this comparison and saves
`flow_contour.png`, `density_contour.png`, `velocity_profile.png`
(analytic parabola overlaid).

```
python run.py poiseuille --set driver=pressure
python run.py poiseuille --set driver=pressure --plot   # prints the analytic comparison, saves flow/density/profile PNGs
```

### driver=velocity

Driven by a Zou-He parabolic velocity inlet on the left (peak
`u_max`, the same `H_eff = ny - 2` convention), no body force. The
outlet scheme on the right is selectable: `--set outflow=pressure` (a Zou-He
pressure outlet), `convective` or
`zero_gradient`. The check is that the developed centerline velocity equals
the prescribed inlet peak and that the outlet does not distort the fully
developed parabola; `--plot` prints the centerline comparison, saves
`flow_contour.png`, `density_contour.png`, `velocity_profile.png`, and
overlays the prescribed parabola on the measured profile.

```
python run.py poiseuille --set driver=velocity
python run.py poiseuille --set driver=velocity --set outflow=zero_gradient   # zero-gradient outlet instead of the default pressure one
python run.py poiseuille --set driver=velocity --plot   # prints the centerline comparison, saves flow/density/profile PNGs
```

The pressure- and velocity-driven modes exchange mass with the reservoir
through the Zou-He/outflow strips, so mass is **not conserved by design**
(`test_cases.py` covers every driver/outlet combination and asserts
fluid-only mass conservation only for `driver=force`).

## Demo: flow past a cylinder

`python run.py cylinder` runs flow past a circular cylinder: the Poiseuille
pattern (a force-driven channel, periodic in x, no-slip top/bottom walls)
with a circular no-slip obstacle of `radius` centered at `(nx/4, ny/2)`
merged into the wall mask, initialized at the analytic parabolic profile of
the unobstructed channel plus a deterministic `u_y` symmetry-breaking
seed (grid-parity independent shedding) so the wake develops on an advective
time scale. On the defaults `nu = 0.01`, the force sustains
`u_max ~ 0.05` (Ma ~ 0.09), and the obstacle gives a blockage of ~ 16%.
Above the critical Reynolds number the wake sheds a
Kármán vortex street of alternating vortices. The run logs
`mass / u_max / mean_ux / probe_uy` every `log_every` steps and captures
velocity/vorticity snapshots every `snapshot_every` steps, where `probe_uy`
is the transverse velocity at the wake centerline probe
`(x, y) = (3/4 nx, ny/2)`:
its oscillation is the shedding evidence. The wall and obstacle entries use
the plain `BCs_no_slip` hook: the logged `mass` is fluid-only (the solid
nodes' parked values excluded), conserved to machine precision for this
closed configuration, while global mass includes those non-physical parked
values and is asserted nowhere. The configured radius is validated in
`Config.__post_init__`: a disk whose staircase extent would leave the grid
raises `ValueError` naming the radius and the maximum at that centre (the
disk must stay strictly inside the grid). All defaults live in `Config` in
`lbm_ai/cases/cylinder.py` (the source of truth); override any of them
with `--set KEY=VALUE`.

```
python run.py cylinder
python run.py cylinder --plot   # also saves cell-colored vorticity/u_x/u_y snapshots + cylinder_probe.png
```

With `--plot`, the run prints the estimated `Re = U*D/nu` and
`St = f*D/U` (shedding frequency `f` from zero crossings of the probe trace
in the developed second half of the history, `U` the developed mean
through-flow velocity) — with the defaults the measured values are
`Re = 54` (`U = 0.027`) and `St ~ 0.19` (the St estimate requires a
developed wake: the shedding period is T ~ 3000-4000 steps on the
defaults, so a default-length run covers only ~5 periods) — and saves
vorticity/u_x/u_y snapshots plus `cylinder_probe.png`. Caveats: the boolean
mask makes a staircase cylinder, the periodic channel lets the wake wrap
into the upstream flow, and the shared periodic vorticity is qualitative at
the wall-adjacent rows. If `St = 0`, the flow is *probably* sub-critical
(raise `force_x` or lower `tau`) — but a zero can also mean the wake is
still under-developed or the probe trace under-sampled: before changing
parameters, run longer and check whether the probe trace is actually
oscillating.

## Demo: cylinder wake in an open channel (cylinder_wake)

`python run.py cylinder_wake` runs the Kármán street in an open channel
instead of the forced periodic one: a uniform Zou-He velocity inlet
`u_in` on the left, free-slip top/bottom walls, a circular no-slip
obstacle (diameter `D = 2*radius`) at `(nx/4, ny/2)`, a deterministic
`u_y` seed, and a selectable convective/zero-gradient outflow on the
right (`--set outflow=...`). On the defaults `nu = 0.0167`, for an
estimated `Re = U*D/nu ~ 240`
(unmeasured; well above the circular-cylinder shedding onset). The
configured radius is validated in `Config.__post_init__`: a disk whose
staircase extent would leave the grid raises `ValueError` naming the radius
and the maximum at that centre (the disk must stay strictly inside the
grid). Diagnostics include `probe_uy` at a downstream probe
(`cx + 4R`, mid-height, clamped inside the domain); `--plot` estimates `Re`
and `St` from the probe trace, compares `St` against the empirical
circular-cylinder correlation `0.212*(1 - 21.2/Re)`, and saves
`wake_{vorticity,velocity_x,velocity_y}_<step>.png` per snapshot plus
`wake_probe.png`. All defaults live in `Config` in
`lbm_ai/cases/cylinder_wake.py` (the source of truth); override any of them
with `--set KEY=VALUE`.

```
python run.py cylinder_wake
python run.py cylinder_wake --set outflow=zero_gradient   # zero-gradient outlet instead of the default convective one
python run.py cylinder_wake --plot   # prints Re/St estimates, saves wake field PNGs + wake_probe.png
```

## Demo: Kelvin-Helmholtz

`python run.py kelvin_helmholtz` runs a 2D Kelvin-Helmholtz instability in a
fully periodic box (no walls, no body force): two counter-flowing smooth streams
`u_x(y) = u0*tanh(ny/(2*pi*delta) * sin(2*pi*y/ny))` with shear-layer half-width
`delta` (flat ±u0 plateaus, layers at `y = ny/2` and across the periodic
`y` wrap), plus a small seed perturbation `u_y(x) = amplitude * sin(4*pi*x/nx)`
at the most amplified wavelength (mode `m = 2`); on the defaults
`nu = 0.00067`. It prints mass
(conserved), kinetic energy, enstrophy, max |u| and max |u_y| every `log_every`
steps, and stores velocity/vorticity snapshots at step 0, every
`snapshot_every` steps, and the final step. All defaults live in `Config` in
`lbm_ai/cases/kelvin_helmholtz.py` (the source of truth); override any of
them with `--set KEY=VALUE`.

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
`u_y = -u0*sin(2*pi*x/nx)*cos(2*pi*y/ny)`; on the defaults `nu = 0.1`. It is
an exact Navier-Stokes solution that decays without changing shape:
`u(t) = u(0)*exp(-nu*(k_x^2 + k_y^2)*t)` and therefore
`ke(t) = ke(0)*exp(-2*nu*(k_x^2 + k_y^2)*t)`. With `--plot`, the run prints
the analytic KE decay rate `2*nu*(k_x^2 + k_y^2)` against the rate fitted
from the logged history (on the defaults: analytic 3.855314e-03 vs fitted
3.856628e-03, agreeing within 0.04% — the residual is the finite-Mach,
finite-tau BGK bulk-viscosity error) and the field-level check
`max |u_sim - u_analytic|` against the exact Navier-Stokes solution at
`t = steps` (2.3e-06 on the defaults), exactly like the
Poiseuille case compares `u_max` against the analytic parabola. All defaults
live in `Config` in `lbm_ai/cases/taylor_green.py` (the source of truth);
override any of them with `--set KEY=VALUE`.

```
python run.py taylor_green
python run.py taylor_green --plot   # also saves cell-colored vorticity/u_x/u_y snapshots + tg_energy.png
```

With `--plot`, `tg_{vorticity,velocity_x,velocity_y}_<step>.png` field snapshots
are saved per snapshot, plus `tg_energy.png` with the analytic exponential
overlaid on the measured KE history.

## Demo: decaying 2D turbulence

`python run.py turbulence` runs decaying 2D turbulence in a fully periodic
box (no walls, no force), initialized with a divergence-free band-limited
random velocity field built from an FFT streamfunction (fixed RNG
`seed`, band-limit `k_cut`, peak speed `u0`), driving the
inverse cascade: small vortices merge into larger coherent vortices.
Snapshots include vorticity, Okubo-Weiss
`W = s_n^2 + s_s^2 - omega^2`, speed, enstrophy density, and non-equilibrium
`|f - f_eq|`. With `--plot`, seven field PNGs are saved per snapshot
(`turb_{vorticity,okubo_weiss,speed,enstrophy_density,non_equilibrium,velocity_x,velocity_y}_<step>.png`)
plus `turb_energy.png`. All defaults live in `Config` in
`lbm_ai/cases/turbulence.py` (the source of truth); override any of them
with `--set KEY=VALUE`.

```
python run.py turbulence
python run.py turbulence --plot   # saves the seven field PNGs per snapshot + turb_energy.png
```

## Demo: experiment (playground)

`python run.py experiment` is a playground/template case for trying out
boundary-condition and initial-velocity combinations: a uniform stream
`u0` plus a small sinusoidal `u_y` seed over
a no-slip bottom wall and a free-slip top wall, no body force. It validates
nothing — it exists to be copied and modified; `--plot`
saves the same seven-field snapshots and history plot as the turbulence
case (`turb_*` PNGs plus `turb_energy.png`). All defaults live in `Config`
in `lbm_ai/cases/experiment.py` (the source of truth); override any of
them with `--set KEY=VALUE`.

```
python run.py experiment
python run.py experiment --plot
```

## License

MIT (see `LICENSE`).
