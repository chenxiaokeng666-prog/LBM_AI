# LBM_AI

Minimal, pure-NumPy 2D lattice Boltzmann (LBM) framework: D2Q9 lattice, BGK
collision operator, and a reusable boundary-condition toolbox — no-slip
(half-way bounce-back), free-slip (half-way specular reflection), Zou-He
velocity and pressure inlets/outlets, zero-gradient and convective open
outflow, plus an explicit periodic edge-refill hook (`BCs_periodic`) on
plain-shift streaming — plus a small case-based runner so every scenario is
one interchangeable module driven by a single CLI.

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
scheme is **first-order accurate in F**. It is *effectively* applied at the
fluid nodes only: `Simulation.step()` collides (and forces) the full array
first and then restores the pre-collision values at the solid nodes
(collide-then-restore, see the Wall-location convention below). Each step
adds momentum `F` per fluid node, giving the expected parabolic Poiseuille
profile in a steady channel.

### Wall-location convention

Boundary conditions act **after streaming, on the fluid nodes adjacent to the
solid masks**: each scheme reconstructs the populations that streamed in from
inside the solid (which carry the solid nodes' non-physical parked values).
Solid nodes are not collided — implemented as **collide-then-restore**:
`Simulation.step()` collides the full array and then assigns
`f_post[:, solid] = self.f[:, solid]`, with `solid` the union of all boundary
masks, so the solid nodes end the collision phase with their pre-collision
populations. Each hook then overwrites the populations that streamed in from
its own mask, so within a single mask the solid values do not reach the fluid.
Write isolation across masks is guarded by the union contract: every hook
receives `solid`, the union of all boundary masks, and writes only to nodes
that are fluid in that union, so no hook can contaminate another mask's
solid nodes (`BCs_periodic`'s solid-edge refill is the one documented
exception, kept so the solid contents stay bitwise identical to the old
wrapped streaming; the parked solid values are non-physical and invisible
to the fluid). Nodes shared by two masks are written by both hooks; which
reconstruction survives is decided by the ordering rule below.

No-slip is genuine link-wise **half-way bounce-back**: a population leaving a
fluid node toward the wall returns to the same node with the opposite direction
one step later, so the effective wall planes sit half a lattice spacing
outside the solid rows (y = 0.5 and y = ny - 1.5 for full solid rows), and the
effective channel height is `H_eff = ny - 2`. The analytic centerline velocity
used by the poiseuille case is therefore `u_max = F * H_eff^2 / (8 * nu)` with
`H_eff = ny - 2`. Because the boundary hook reconstructs populations at
fluid boundary nodes from the pre-streaming state, the framework already
hosts further link-wise schemes in the same style: the Zou-He velocity and
pressure boundaries and the open outflow schemes below are implemented this
way. What remains future work: y-normal open boundaries, non-equilibrium
extrapolation, and interpolated bounce-back for curved walls.

Free-slip is half-way **specular reflection** on the same fluid boundary
nodes: the normal velocity component reverses, the tangential component is
preserved, so diagonal populations return to the neighbouring node shifted
along the wall (axis-aligned walls only; non-axis-aligned masks raise
`ValueError`).

### Boundary schemes

Streaming is a **plain in-domain shift** (`streaming_operator` in
`lbm_ai/core.py`): each population moves one node along its velocity with
no wrap-around, and the output is zero-initialized, so every slot whose
source lies outside the domain starts empty until a hook fills it. Every
hook in `Simulation.boundaries` shares one contract: the signature is
`bc(f, f_post, mask, solid)` and it acts **after streaming, on the fluid
nodes adjacent to a boolean solid mask**, reconstructing the populations
that streamed in from inside the solid — `f` is the post-streaming state,
`f_post` the post-collision, pre-streaming state, `mask` the hook's own
mask, and `solid` the union of all boundary masks. Writes are
**union-restricted**: a hook writes only to nodes that are fluid in that
union (direct calls may omit `solid`, which then defaults to the hook's
own mask). Solid nodes (the union of all boundary masks) keep their
pre-collision populations via the collide-then-restore in
`Simulation.step()` (see the Wall-location convention above). The schemes,
all in `lbm_ai/boundaries.py`:

- **No-slip** — `BCs_no_slip(f, f_post, mask, solid)`: half-way bounce-back,
  `g[opp(i)] = f_post[i]` on the fluid nodes facing a solid in direction
  `i`; the effective wall planes sit half a lattice spacing outside the
  solid rows (`H_eff = ny - 2` for full rows, see the Wall-location
  convention above). Accepts arbitrary boolean solids (rows, disks).
- **Free-slip** — `BCs_free_slip(f, f_post, mask, solid)`: half-way specular
  reflection as above; diagonal populations arrive from the neighbour
  shifted along the wall. The mask must be axis-aligned (constant along x
  or along y), otherwise `ValueError`.
- **Periodic** — `BCs_periodic(f, f_post, mask, solid)`: the explicit
  periodic hook. Its mask entry is all-`False` (the hook owns no solids;
  anything else raises `ValueError`), and it is listed first: for every
  moving direction it refills the edge slots whose streaming source lies
  outside the domain (corners included) with the value the old wrapped
  streaming would have delivered, reading the fully wrapped `f_post`.
  Refills cover fluid and solid nodes alike — the documented exception to
  the union-restricted writes — keeping the solid contents bitwise
  identical to the old wrapped streaming; the parked solid values are
  non-physical and invisible to the fluid-only mass. One hook serves both
  fully periodic domains and "periodic in x, walls in y" domains.
- **Zou-He velocity** — `BCs_velocity_zou_he(u)`, a **factory** returning
  a `bc(f, f_post, mask, solid)` closure: prescribes `u = (u_x, u_y)` per row
  (each a scalar or a length-`ny` array; a 1D `u_x` gives a parabolic
  inlet); density follows from the mass identity with the prescribed
  `u_x`, the streamwise unknown by non-equilibrium bounce-back against its
  opposite (`g_1 = f_3 + (2/3) rho u_x` at a left strip), and the two
  diagonal unknowns from the mass and y-momentum identities.
- **Zou-He pressure** — `BCs_pressure_zou_he(rho)`, a **factory**: prescribes
  `rho` per row; `u_x` follows from the mass identity, the streamwise
  unknown by non-equilibrium bounce-back (`g_1 = f_3 + (2/3) rho u_x` at a
  left strip), and the two diagonal unknowns from the mass and
  y-momentum identities with the standard zero-tangential-velocity
  contract `u_y = 0`: `f_5 + f_8` from the mass identity and
  `f_5 - f_8 = (f_4 - f_2) + (f_7 - f_6)` at a left strip (mirrored on the
  right). An earlier opposite-pair closure (`f_5 = f_6 + rho*u_x/6`,
  `f_8 = f_7 + rho*u_x/6`) conserved density to machine precision but
  silently injected tangential momentum (up to `|u_y| ~ 0.06` on
  non-equilibrium fields), biasing the pressure-driven Poiseuille
  centerline by ~7%; `tests/test_boundaries.py` now asserts both
  identities exactly.
- **Zero-gradient outflow** — `BCs_outflow_zero_gradient(f, f_post, mask, solid)`:
  each unknown population at the boundary column is copied from the same
  population at the interior column, so whatever leaves the interior passes
  through unchanged.
- **Convective outflow** — `BCs_outflow_convective(U_c=None)`, a
  **factory**: discretizes `df/dt + U_c df/dn = 0` with forward Euler in
  time and a one-sided upwind difference in space, both at the previous
  step; `U_c` is signed and computed adaptively as the interior-column mean
  `u_x` when not given, clamped to `|U_c| <= 1` for explicit upwind
  stability. The closure is stateful: on the first call it falls back to
  the zero-gradient copy, and re-running a `Simulation` reuses the stored
  previous-step state.

Mask contracts, per family:

- **Walls** (no-slip): arbitrary boolean solids.
- **Free-slip:** axis-aligned masks only (constant along x or along y),
  else `ValueError`.
- **Zou-He and outflow:** one-node-thick solid strips, constant along y,
  flush with exactly one x-edge (column 0 or `nx-1`); the scheme acts on
  the adjacent fluid column (1 or `nx-2`), and the outflow schemes also
  read an interior column (2 or `nx-3`). Anything else raises `ValueError`.
  x-normal boundaries only; y-normal open boundaries do not exist yet.

**First-step edge-coverage validation:** plain-shift streaming silently
drops every population whose source lies outside the domain, so before the
first step `Simulation` checks each of the four domain edges: an edge must
be fully solid in the union mask, or the `BCs_periodic` hook must be
registered — otherwise a `ValueError` naming the edge is raised.

**Ordering rule:** hooks in `Simulation.boundaries` apply in order, and on
nodes shared by two masks the **last BC applied wins** — so the cases list
the `BCs_periodic` entry first (its refill reproduces the old wrapped
streaming; the wall hooks overwrite their own targets afterwards), the
wall entries before the Zou-He/outflow edge entries (the wall/inlet
corners inherit the open-boundary reconstruction).

**Stability caveat:** Zou-He boundaries lose stability at small `tau`; the
open-channel cases therefore default to moderate `tau` (0.9 for the
Poiseuille variants, 0.55 for `cylinder_wake`).

**Future work:** y-normal open boundaries, non-equilibrium extrapolation,
and interpolated bounce-back for curved walls.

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
├── scripts/
│   └── scan_tg_tau.py         # Taylor-Green tau scan: measured vs analytic KE decay rate, saves outputs/scan_tg/tau_scan.png
├── lbm_ai/
│   ├── __init__.py            # re-exports Simulation, core helpers, wall BCs, __version__
│   ├── core.py                # equilibrium, collision, streaming, observables; re-exports c, w, opp from lattices.py
│   ├── lattices.py            # Lattice bundle + D2Q9 instance; D3Q19 goes here later
│   ├── boundaries.py          # post-streaming BCs on boolean masks: no-slip, free-slip, periodic edge refill, Zou-He velocity/pressure, zero-gradient/convective outflow, BCs_check_mask
│   ├── simulation.py          # Simulation: step() = collide -> stream -> boundaries
│   ├── runner.py              # THE one main loop: run_case() + history + snapshots + output writing
│   ├── plotting.py            # generic plot helpers, lazy matplotlib (Agg)
│   ├── cli.py                 # argparse + --set overrides + CASES registry dispatch
│   └── cases/
│       ├── __init__.py        # CASES registry dict (all seven registered cases)
│       ├── base.py            # CaseConfig base dataclass (steps, log_every, outdir, plot)
│       ├── fields.py          # shared physics/helpers: vorticity, Okubo-Weiss, periodic diagnostics, wake Re/St estimates, flow-snapshot PNGs
│       ├── poiseuille.py      # channel Poiseuille case: driver = force / pressure / velocity, selectable outlet
│       ├── cylinder.py        # periodic forced channel with a circular obstacle: Kármán vortex street
│       ├── cylinder_wake.py   # Kármán street in an open channel (Zou-He inlet, open outflow)
│       ├── kelvin_helmholtz.py # periodic Kelvin-Helmholtz case
│       ├── taylor_green.py    # periodic decaying Taylor-Green vortex case
│       ├── turbulence.py      # periodic decaying 2D turbulence case
│       └── experiment.py      # playground/template case for boundary-condition and initial-velocity experiments
├── tests/                     # pytest suite (CI: .github/workflows/tests.yml)
└── outputs/                   # gitignored; one timestamped dir per run
```

- `lbm_ai/__init__.py` — re-exports `Simulation`, the core helpers
  (`equilibrium`, `collision_operator_BGK`, `streaming_operator`,
  `macroscopic_observables`, `c`, `w`, `opp`), `BCs_check_mask`,
  `BCs_no_slip`, `BCs_free_slip`, and `__version__`. The Zou-He and outflow
  BCs are **not** re-exported and must be imported from `lbm_ai.boundaries`.

- `lbm_ai/lattices.py` — defines the `Lattice` bundle and `D2Q9`; every core
  operator accepts `lattice=` with D2Q9 as the default.
- `lbm_ai/core.py` — `equilibrium()`,
  `collision_operator_BGK()` (the single collision path, with optional
  forcing), `streaming_operator()` (plain in-domain shift, no wrap-around),
  `macroscopic_observables()` -> `rho, u`; the D2Q9 constants (`c`, `w`,
  `opp`) are defined in `lattices.py` and only re-bound here as module
  aliases (`c, w, opp = D2Q9.c, D2Q9.w, D2Q9.opp`).
- `lbm_ai/boundaries.py` — the boundary-condition toolbox acting **after
  streaming, on the fluid nodes adjacent to the boolean solid masks**; the
  schemes, their closures, the per-family mask contracts, the edge-coverage
  validation, the ordering rule and the stability caveat are documented
  once in the **Boundary schemes** subsection above. Public functions:
  `BCs_check_mask(f, mask)` (validates the mask shape against `f`),
  `BCs_no_slip(f, f_post, mask, solid)`, `BCs_free_slip(f, f_post, mask,
  solid)`, `BCs_periodic(f, f_post, mask, solid)` (the periodic edge
  refill), and the factories `BCs_velocity_zou_he(u)`,
  `BCs_pressure_zou_he(rho)`, `BCs_outflow_convective(U_c=None)` plus the
  plain `BCs_outflow_zero_gradient(f, f_post, mask, solid)`; the Zou-He
  and outflow schemes share one `_edge_strip` mask validator
  (one-node-thick solid strip, constant along y, flush with exactly one
  x-edge).

- `lbm_ai/simulation.py` —
  `Simulation(nx, ny, tau, rho=1.0, force=None, lattice=D2Q9, collide=collision_operator_BGK)`
  holding `f`; `boundaries` is a list of `(mask, bc)` pairs applied in order
  after streaming, each called as `bc(f, f_post, mask, solid)` with
  `solid` the union of all boundary masks (default
  `[(sim.wall, BCs_no_slip)]`);
  `initialize(rho, u)` sets `f = equilibrium(rho, u)`;
  `step()` = collide -> stream -> boundaries, where the collision (and
  forcing) is evaluated on the **full array** and then reverted at the solid
  nodes — `f_post[:, solid] = self.f[:, solid]` with `solid` the union of all
  boundary masks (collide-then-restore, so the solid nodes end the collision
  phase unchanged rather than being skipped); the first step validates edge
  coverage (every domain edge fully solid in the union or covered by
  `BCs_periodic`, else `ValueError` naming the edge); `run(n_steps)`;
  `flow_observables()` -> `(rho, u, u_max, mean_ux)`, where `rho` and `u` are
  the full fields but the scalar diagnostics `u_max` and `mean_ux` are computed
  over the fluid nodes only, excluding the solid nodes of all boundary masks
  (which carry non-physical boundary populations); `nu` property with
  `nu = (tau - 0.5)/3`. The constructor validates positive grid sizes,
  `tau > 0.5`, `rho > 0`, and the force shape `(D, ny, nx)`, where `D` is the
  lattice's spatial dimension count (2 for D2Q9), and initializes
  `f = equilibrium(rho, 0)`.

  The two keyword injection points after `force` are the framework's
  extension mechanism:

  - `lattice=`: a frozen `Lattice` bundle (`c`, `w`, `opp`) from
    `lbm_ai/lattices.py`; every core operator takes `lattice=` with D2Q9 as
    the default, so D3Q19 would slot in here.
  - `collide=`: the collision operator, with the contract
    `collide(f, tau, force=None, lattice=D2Q9) -> f_post`; BGK is the
    default, and an MRT operator could slot in here without touching the
    architecture.
- `lbm_ai/runner.py` — the single main loop: `run_case(case, cfg)` builds the
  simulation via `case.build(cfg)`, steps it, logs `case.diagnostics(sim)`
  every `cfg.log_every` steps, captures `case.snapshot(sim)` at step 0, every
  `cfg.snapshot_every` steps and the final step, and writes
  `<outdir>/<YYYYmmdd-HHMMSS>/{history.csv, config.json, final.npz}`
  (plus PNGs via `case.finalize` when `--plot` is given). Before anything
  else, `run_case` validates the case contract up front
  (`validate_case` from `lbm_ai/cases/base.py`): a module missing
  `Config`, `build` or `diagnostics` raises a `TypeError` naming them,
  instead of failing later with an opaque `AttributeError`. The output
  directory comes from `_unique_outdir(cfg.outdir)`: the plain
  `<YYYYmmdd-HHMMSS>` name, and if that path already exists a `-1`, `-2`,
  ... suffix is appended (re-checked each time), so two runs started in the
  same second never overwrite each other. `history.csv` is written by
  `csv.DictWriter` with the first logged row's keys as the header — `step`
  first, then the names returned by `case.diagnostics(sim)` — one row per
  logged step (step 0, every `log_every` steps, and the final step).
  `snapshots.npz` is written only when the case actually produced snapshots:
  `snapshot_every` is an optional `CaseConfig` field read via `getattr`, so
  a case without it (or without a `snapshot` function) captures only step 0
  and the final step (or none at all).
- `lbm_ai/cases/` — one module per scenario. A case provides `Config` (a
  `CaseConfig` dataclass), `build(cfg) -> Simulation`,
  `diagnostics(sim) -> dict`, and optionally `snapshot(sim)` and
  `finalize(sim, history, snapshots, cfg, outdir)`. Cases contain no time
  loop, no argparse and no matplotlib boilerplate.
- `lbm_ai/cli.py` — `python run.py <case> [--set KEY=VALUE ...] [--plot]`;
  also `python -m lbm_ai.cli ...` and the installed `lbm-run ...` script.
  Each `--set KEY=VALUE` is validated against the case's `Config` fields:
  unknown keys exit with an error listing the valid ones, and the value is
  coerced to the field's type annotation — `bool` accepts `1/true/yes/on`
  (case-insensitive) as true and anything else as false, `int`/`float` are
  parsed, `Optional[X]` additionally accepts `none`/`null` as `None` (then
  coerces to `X`), and anything else is kept as the raw string; an
  unparseable value exits with an error. `--set plot=...` is rejected with
  "use the --plot flag instead of --set plot=..." — the flag is the only
  way to set `plot`.
- `tests/` — pytest suite run in CI by `.github/workflows/tests.yml`.

## Cases

Every case registered in `CASES` (`lbm_ai/cases/__init__.py`) at a glance:

| Case                  | Driving                                                                              | Walls                               | Mass   | Validates against                                                 |
| --------------------- | ------------------------------------------------------------------------------------ | ----------------------------------- | ------ | ---------------------------------------------------------------- |
| `poiseuille`          | selectable `driver`: `force` (body force, periodic x), `pressure` (Zou-He `rho_in`/`rho_out`), or `velocity` (Zou-He parabolic inlet + selectable outlet: `pressure` / `convective` / `zero_gradient`) | no-slip top/bottom rows | closed for `force`, open otherwise | analytic parabola per driver (`F*H_eff^2/(8*nu)`, `delta_rho*H_eff^2/(24*rho*nu*L)`); `velocity`: developed centerline equals the prescribed inlet parabola |
| `cylinder`            | body force, periodic channel                                                        | no-slip walls + circular obstacle   | closed | `Re` and `St` estimated from the wake-probe `u_y` trace          |
| `cylinder_wake`       | Zou-He uniform velocity inlet + selectable outflow                                   | free-slip walls + circular obstacle | open   | `St` vs empirical `0.212*(1 - 21.2/Re)`                          |
| `kelvin_helmholtz`    | decaying IC, fully periodic                                                          | none                                | closed | qualitative shear-layer roll-up (KE/enstrophy history)          |
| `taylor_green`        | decaying IC, fully periodic                                                          | none                                | closed | analytic KE decay rate `2*nu*(kx^2 + ky^2)`                      |
| `turbulence`          | decaying IC, fully periodic                                                          | none                                | closed | qualitative inverse cascade into larger vortices                |
| `experiment`          | playground: uniform stream + sine seed IC, no force                                  | no-slip bottom + free-slip top      | closed | none (playground case)                                          |

Mass: "closed" configurations conserve **fluid-only** mass — the quantity
the diagnostics report and the tests assert, with the solid nodes'
non-physical parked values excluded — to machine precision; **global**
mass includes those parked values and is asserted nowhere. "Open" ones
exchange mass with the reservoir through their inlets/outlets, so mass is
**not conserved by design**, and the test suite exempts them (for
`poiseuille` this depends on `driver`: `force` is closed, `pressure` and
`velocity` are open — `test_cases.py` covers every driver/outlet
combination explicitly).

Every case is one module in `lbm_ai/cases/` providing `Config`, `build(cfg)`,
`diagnostics(sim)`, and optionally `snapshot(sim)` / `finalize(...)`; the time
loop lives only in `lbm_ai/runner.py`. The `## Demo:` sections below cover
each case individually.

## Run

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
python run.py poiseuille --set steps=2000 --set nx=32 --set ny=16
python run.py kelvin_helmholtz --set u0=0.06 --plot
```

The case registry is `CASES` in `lbm_ai/cases/__init__.py` (seven registered
cases).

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
     `tests/test_cases.py`, which asserts mass conservation only for
     `driver="force"`. If your new case's openness depends on its Config
     the same way, follow that pattern rather than the flag.
   - When a case combines walls with Zou-He/outflow boundaries, list the
     wall entries **before** the open-boundary entries in
     `Simulation.boundaries`, so shared corner nodes inherit the
     open-boundary reconstruction (the last BC applied wins).

## Tests

```
pip install pytest
python -m pytest -q
```

The suite covers:

- `tests/test_lbm.py` — fluid-only mass conserved to machine precision over
  many steps in a forced channel (global mass, which includes the solid
  nodes' non-physical parked values, is asserted nowhere), and an exact
  `equilibrium` / `macroscopic_observables` round trip on random fields.
- `tests/test_boundaries.py` — the mask-shape `ValueError`, half-way
  bounce-back reconstruction at the boundary fluid nodes, half-way specular
  reflection on axis-aligned walls (both y-normal and x-normal), the
  non-axis-aligned-mask `ValueError`, and the Zou-He moment identities on
  synthetic non-equilibrium fields (both sides): the velocity BC
  reproduces the prescribed `(u_x, u_y)` exactly, the pressure BC the
  prescribed `rho` and the zero-tangential-velocity contract `u_y = 0`
  exactly — the regression test for the faulty opposite-pair diagonal
  closure, which conserved `rho` but left `|u_y| ~ 0.06`.
- `tests/test_cases.py` — a parametrized smoke run of **every registered
  case** through `run_case` (tiny grid, few steps): history recorded, final
  state finite, fluid-only mass conserved (global mass, which includes the
  solid nodes' non-physical parked values, is asserted nowhere). The mass
  assertion is skipped for cases whose module sets `OPEN_BOUNDARY = True`,
  because open inlets/outlets exchange mass with the reservoir by design,
  so fluid mass is not conserved for exactly those cases. The module-level
  flag cannot
  express `poiseuille` (openness depends on `Config.driver`, not the
  module), so two dedicated tests cover it: `test_poiseuille_modes`
  (parametrized over every driver/outlet combination; history and finiteness
  always, mass conservation asserted only for `driver="force"`) and
  `test_poiseuille_mode_validation` (unknown `driver` or `outflow` names
  raise `ValueError` at `Config` construction, i.e. in `__post_init__`), and
  `test_poiseuille_pressure_analytic` (the pressure-driven channel reaches
  the analytic steady parabola
  `u_max = delta_rho*H_eff^2/(24*rho*nu*L)` within 2%, with negligible
  fluid `|u_y|` — the faulty diagonal closure missed by ~7%).
- `tests/test_plotting.py` — a `save_heatmap` PNG smoke test, skipped when
  matplotlib is not installed.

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

## Demo: channel Poiseuille (poiseuille)

`python run.py poiseuille` runs channel Poiseuille flow with a selectable
driving mechanism via `--set driver=...`. All modes share `nx=64`, `ny=32`,
`tau=0.9` (so `nu = (0.9 - 0.5)/3 = 0.1333`; moderate tau because Zou-He
loses stability at small tau), `rho=1.0`, no-slip top/bottom walls (boolean
mask rows, half-way bounce-back), `N = 20000` steps and one log row every
1000 steps. Each run writes
`outputs/poiseuille/<timestamp>/{history.csv, config.json, final.npz}`.
`mass` is the fluid-only mass (the solid wall rows are excluded, their
populations being non-physical parked values rather than fluid state),
while `u_max` and `mean_ux` — printed and in the `history.csv` columns —
likewise exclude the solid wall rows.

### driver=force (default)

Periodic in x, constant body force `force_x = 1e-5` per node, initialized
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
`u_max = F H_eff^2/(8 nu)`, `H_eff = ny - 2` (see the
Wall-location convention above): `1e-5 * 30^2 / (8 * 0.13333) = 0.0084375`,
within 0.2% of the measured `0.0084218` (the small deficit is discrete
sampling of the parabola vertex at half-integer row positions); `--plot`
prints this comparison and saves the profile with the analytic parabola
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
inlet `rho_in = 1.005` on the left, a pressure outlet `rho_out = 0.995` on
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
`u_max = 0.05`, the same `H_eff = ny - 2` convention), no body force. The
outlet scheme on the right is selectable: `--set outflow=pressure` (a Zou-He
pressure outlet at `rho_out = 1.0`, the default), `convective` or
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
the unobstructed channel plus a deterministic 1% `u_y` symmetry-breaking
seed (without it, a mirror-symmetric grid — odd `ny` — would never shed;
shedding is now grid-parity independent) so the wake develops on an advective
time scale. Defaults: `nx=512`, `ny=128`, `tau=0.53` (so `nu = 0.01`),
`force_x=2.5e-7` (so `u_max ~ 0.05`, Ma ~ 0.09), `radius=10` (blockage
~ 16%), for 20000 steps. Above the critical Reynolds number the wake sheds a
Kármán vortex street of alternating vortices. The run logs
`mass / u_max / mean_ux / probe_uy` every 100 steps and captures
velocity/vorticity snapshots every 1000 steps, where `probe_uy` is the
transverse velocity at the wake centerline probe `(x, y) = (3/4 nx, ny/2)`:
its oscillation is the shedding evidence. The wall and obstacle entries use
the plain `BCs_no_slip` hook: the logged `mass` is fluid-only (the solid
nodes' parked values excluded), conserved to machine precision for this
closed configuration, while global mass includes those non-physical
parked values and is asserted nowhere.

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
defaults, so 20000 steps covers only ~5 periods; the higher unobstructed-
channel estimate `Re ~ 66` from the analytic profile does not survive the
wake's drag) — and saves vorticity/u_x/u_y snapshots plus
`cylinder_probe.png`. Caveats: the boolean mask makes a staircase cylinder,
the periodic channel lets the wake wrap into the upstream flow, and the
shared periodic vorticity is qualitative at the wall-adjacent rows. If
`St = 0`, the flow is *probably* sub-critical (raise `force_x` or lower
`tau`) — but a zero can also mean the wake is still under-developed or the
probe trace under-sampled: the estimate needs a developed wake and several
shedding periods inside the logged window (the defaults cover only ~5),
so before changing parameters, run longer and check whether the probe
trace is actually oscillating.

## Demo: cylinder wake in an open channel (cylinder_wake)

`python run.py cylinder_wake` runs the Kármán street in an open channel
instead of the forced periodic one: a uniform Zou-He velocity inlet
`u_in = 0.1` on the left, free-slip top/bottom walls, a circular no-slip
obstacle (`radius = 20`) at `(nx/4, ny/2)`, a deterministic 1% `u_y` seed,
and a selectable convective/zero-gradient outflow on the right
(`--set outflow=...`, convective by default). Defaults `nx=400`, `ny=128`,
`tau=0.55` (so `nu = 0.0167`; the inlet-based estimate is
`Re = u_in*D/nu ~ 240` with `D = 40`, above the shedding onset
~47), 14000 steps, one log row every 100 steps, snapshots every 100.
Diagnostics include `probe_uy` at a downstream probe (`cx + 4R`, mid-height,
clamped inside the domain); `--plot` estimates `Re` and `St` from the probe
trace, compares `St` against the empirical circular-cylinder correlation
`0.212*(1 - 21.2/Re)`, and saves
`wake_{vorticity,velocity_x,velocity_y}_<step>.png` per snapshot plus
`wake_probe.png`.

```
python run.py cylinder_wake
python run.py cylinder_wake --set outflow=zero_gradient   # zero-gradient outlet instead of the default convective one
python run.py cylinder_wake --plot   # prints Re/St estimates, saves wake field PNGs + wake_probe.png
```

## Demo: Kelvin-Helmholtz

`python run.py kelvin_helmholtz` runs a 2D Kelvin-Helmholtz instability in a
fully periodic box (no walls, no body force): two counter-flowing smooth streams
`u_x(y) = u0*tanh(ny/(2*pi*delta) * sin(2*pi*y/ny))` with shear-layer half-width
`delta = 4.0` (flat ±u0 plateaus, layers at `y = ny/2` and across the periodic
`y` wrap), plus a small seed perturbation `u_y(x) = amplitude * sin(4*pi*x/nx)`
at the most amplified wavelength (mode `m = 2`), with `nx=ny=128`, `tau=0.502`
(so `nu = 0.00067`), `u0=0.05`, `amplitude=5e-4`, for 3000 steps. It prints mass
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
(so `nu = 0.1`), `u0=0.05`, for 2000 steps, one log row every 200 steps and
velocity/vorticity snapshots every 400 steps. It is an exact Navier-Stokes
solution that decays without changing shape:
`u(t) = u(0)*exp(-nu*(k_x^2 + k_y^2)*t)` and therefore
`ke(t) = ke(0)*exp(-2*nu*(k_x^2 + k_y^2)*t)`. With `--plot`, the run prints
the analytic KE decay rate `2*nu*(k_x^2 + k_y^2)` against the rate fitted
from the logged history (on the defaults: analytic 3.855314e-03 vs fitted
3.856628e-03, agreeing within 0.04% — the residual is the finite-Mach,
finite-tau BGK bulk-viscosity error) and the field-level check
`max |u_sim - u_analytic|` against the exact Navier-Stokes solution at
`t = steps` (2.3e-06 on the defaults, `u0 = 0.05`), exactly like the
Poiseuille case compares `u_max` against the analytic parabola.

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
`seed = 48`, band-limit `k_cut = 3.0`, peak speed `u0 = 0.05`), driving the
inverse cascade: small vortices merge into larger coherent vortices.
Defaults `nx=ny=512`, `tau=0.51`, 200000 steps, one log row and one
snapshot every 2000 steps; outputs go to `outputs/turbulence_test`.
Snapshots include vorticity, Okubo-Weiss `W = s_n^2 + s_s^2 - omega^2`,
speed, enstrophy density, and non-equilibrium `|f - f_eq|`. With `--plot`,
seven field PNGs are saved per snapshot
(`turb_{vorticity,okubo_weiss,speed,enstrophy_density,non_equilibrium,velocity_x,velocity_y}_<step>.png`)
plus `turb_energy.png`.

```
python run.py turbulence
python run.py turbulence --plot   # saves the seven field PNGs per snapshot + turb_energy.png
```

## Demo: experiment (playground)

`python run.py experiment` is a playground/template case for trying out
boundary-condition and initial-velocity combinations: a uniform stream
`u0 = 0.05` plus a small sinusoidal `u_y` seed (amplitude 1% of `u0`) over
a no-slip bottom wall and a free-slip top wall, no body force. Defaults
`nx=ny=96`, `tau=0.505`, 200 steps, one log row and one snapshot every 10
steps. It validates nothing — it exists to be copied and modified; `--plot`
saves the same seven-field snapshots and history plot as the turbulence
case (`turb_*` PNGs plus `turb_energy.png`).

```
python run.py experiment
python run.py experiment --plot
```

## License

MIT (see `LICENSE`).
