# Structure of LBM_AI

How the codebase is organized, the contracts between its parts, and the
conventions any change must respect. The math behind the solver is in
[PHYSICS.md](PHYSICS.md); usage is in the [README](README.md).

## Package layout

```
LBM_AI/
├── README.md                  # usage: install, run, cases, demos
├── PHYSICS.md                 # the theory behind the solver
├── STRUCTURE.md               # this file
├── AGENTS.md                  # instructions for AI coding agents
├── LICENSE                    # MIT
├── .gitignore                 # ignores outputs/ and Python artifacts
├── .github/workflows/tests.yml # CI: pytest on Python 3.10-3.13 + matplotlib plot job on 3.12
├── run.py                     # thin wrapper: from lbm_ai.cli import main; main()
├── pyproject.toml             # lbm-ai package, python >=3.10, dep numpy, extra "plot", script lbm-run
├── requirements.txt           # NumPy only (matplotlib is the optional "plot" extra)
├── conftest.py                # makes the repo root importable for pytest
├── scripts/
│   └── scan_tg_tau.py         # Taylor-Green tau scan: measured vs analytic KE decay rate
├── lbm_ai/
│   ├── __init__.py            # re-exports Simulation, core helpers, wall BCs, __version__
│   ├── core.py                # equilibrium, BGK collision, plain-shift streaming, observables
│   ├── lattices.py            # Lattice bundle + D2Q9 instance
│   ├── boundaries.py          # post-streaming BCs on boolean masks (all schemes + mask validators)
│   ├── simulation.py          # Simulation: step() = collide -> restore solids -> stream -> boundaries
│   ├── runner.py              # THE one main loop: run_case() + history + snapshots + output writing
│   ├── plotting.py            # generic plot helpers, lazy matplotlib (Agg), uniform dpi=450
│   ├── cli.py                 # argparse + --set overrides + CASES registry dispatch
│   └── cases/
│       ├── __init__.py        # CASES registry dict (all six registered cases)
│       ├── base.py            # CaseConfig base dataclass + Case Protocol + validate_case
│       ├── fields.py          # shared physics/helpers: vorticity, Okubo-Weiss, periodic diagnostics, wake Re/St estimates, flow-snapshot PNGs
│       ├── turbulence.py      # periodic decaying 2D turbulence case
│       ├── experiment.py      # playground/template case
│       └── reference_cases/   # the canonical reference cases
│           ├── __init__.py    # regular subpackage, so builds include it
│           ├── poiseuille.py  # channel Poiseuille case: driver = force / pressure / velocity, selectable outlet
│           ├── cylinder.py    # Kármán street in an open channel (Zou-He inlet, open outflow)
│           ├── kelvin_helmholtz.py # periodic Kelvin-Helmholtz case
│           └── taylor_green.py # periodic decaying Taylor-Green vortex case
├── tests/                     # pytest suite (CI: .github/workflows/tests.yml)
└── outputs/                   # gitignored; one timestamped dir per run
```

## Import surface

`lbm_ai/__init__.py` re-exports `Simulation`, the core helpers
(`equilibrium`, `collision_operator_BGK`, `streaming_operator`,
`macroscopic_observables`, `c`, `w`, `opp`), `BCs_check_mask`,
`BCs_no_slip`, `BCs_free_slip`, and `__version__`. The Zou-He, outflow and
periodic BCs are **not** re-exported and must be imported from
`lbm_ai.boundaries`.

## The Simulation and the step order

`Simulation(nx, ny, tau, rho=1.0, force=None, lattice=D2Q9,
collide=collision_operator_BGK)` holds `f`; `boundaries` is a list of
`(mask, bc)` pairs applied in order after streaming (default
`[(sim.wall, BCs_no_slip)]`); `initialize(rho, u)` sets
`f = equilibrium(rho, u)`; `run(n_steps)`; `nu` property with
`nu = (tau - 0.5)/3`; public `solid` property exposing the union of all
boundary masks. The constructor validates positive grid sizes, `tau > 0.5`,
`rho > 0`, the force shape `(D, ny, nx)` and that `collide` is callable, and
initializes `f = equilibrium(rho, 0)`.

`step()` = collide → restore solids → stream → boundaries:

1. Collide the **full array** (including forcing).
2. Revert the solid nodes to their pre-collision state:
   `f_post[:, solid] = self.f[:, solid]`, with `solid` the union of all
   boundary masks (collide-then-restore, so the solid nodes end the
   collision phase unchanged rather than being skipped).
3. Stream: a plain in-domain shift per population into a zero-initialized
   output, no wrap; from-outside slots start at 0.
4. Apply the boundary hooks in list order.

On the first `step()`, `Simulation` validates edge coverage: every domain
edge must be fully solid in the union or served by `BCs_periodic`, else
`ValueError` naming the edge (checked once, cached).

`flow_observables()` returns `(rho, u, u_max, mean_ux)`, where `rho` and
`u` are the full fields but the scalar diagnostics are computed over the
fluid nodes only.

## The boundary-hook contract

Every hook in `Simulation.boundaries` shares one contract: the signature is
`bc(f, f_post, mask, solid)`, acting **after streaming, on the fluid nodes
adjacent to the hook's boolean solid mask**, reconstructing the populations
that streamed in from inside the solid — `f` post-streaming, `f_post`
post-collision pre-streaming, `mask` the hook's own mask, `solid` the union
of all masks (in direct calls `solid` is optional and defaults to the
hook's own mask). Hooks write only union-fluid nodes (`~solid`), so no hook
can corrupt another hook's solids — `BCs_periodic` excepted: it refills all
from-outside slots, fluid and solid alike, to keep plain-shift streaming
plus the periodic hook bitwise identical to wrapped `np.roll` streaming.
Wall-hook neighbour detection is wrap-aware (`np.roll` lookups), safe
unconditionally behind the first-step edge-coverage validation. The schemes
and their formulas are documented in [PHYSICS.md](PHYSICS.md).

## Conventions

- **Masks:** no-slip wall masks are arbitrary boolean solids; free-slip
  wall masks must be axis-aligned (constant along x or y), else
  `ValueError`. Zou-He/outflow masks are one-node-thick solid strips,
  constant along y, flush with exactly one x-edge (column 0 or `nx-1`);
  the scheme acts on the adjacent fluid column (1 or `nx-2`), and the
  outflow schemes also read an interior column (2 or `nx-3`). Anything
  else raises `ValueError`. x-normal only; y-normal open boundaries do
  not exist yet.
- **BC list ordering matters:** hooks apply in order; where two masks hit
  the same node (wall/inlet corners) the **last BC applied wins**, so walls
  are listed before Zou-He/outflow entries, and the `BCs_periodic` entry
  (all-`False` mask) is listed first, so wall hooks overwrite its refills
  at their targets.
- **Mass is fluid-only everywhere:** the `mass` diagnostic and all mass
  assertions in domains with solids count fluid nodes only; solid parked
  values are non-physical by convention. The one global-mass assertion is
  the fully periodic, solid-free wrap test in `tests/test_periodic.py`,
  where global and fluid-only mass coincide.
- **Plain hooks vs factories:** `BCs_no_slip`, `BCs_free_slip`,
  `BCs_outflow_zero_gradient`, `BCs_periodic` are plain functions;
  `BCs_velocity_zou_he(u)`, `BCs_pressure_zou_he(rho)`,
  `BCs_outflow_convective(U_c=None)` are factories returning closures.
  `poiseuille.OUTFLOWS` and `cylinder.OUTFLOWS` map an outlet name to
  a one-argument cfg-taking factory `lambda cfg: <hook>`.
- **Statefulness:** the convective closure keeps previous-step slices; its
  first call falls back to the zero-gradient copy, and re-running a
  `Simulation` reuses the stored state (a fresh `build()` creates a fresh
  closure).
- **Probes:** `cylinder` stashes a `(row, col)` probe
  node on the `Simulation` in `build()` via a module-level `probe(cfg)`
  and reads it in `diagnostics`; the shared `shedding_estimates` works from
  the history.
- **Per-case defaults:** per-case default parameters live only in each
  `Config` in the repo (source of truth); read them there rather than
  trusting prose.

## The case contract

A case is one module in `lbm_ai/cases/` (or its `reference_cases/`
subpackage) providing `Config` (a
`CaseConfig` dataclass), `build(cfg) -> Simulation`,
`diagnostics(sim) -> dict`, and optionally `snapshot(sim)` and
`finalize(sim, history, snapshots, cfg, outdir)`. `snapshot_every` is
optional (read via `getattr`). Cases contain no time loop, no argparse and
no matplotlib boilerplate. `run_case` validates the contract up front
(`validate_case` from `lbm_ai/cases/base.py`): a module missing `Config`,
`build` or `diagnostics` raises a `TypeError` naming them; a `Case`
Protocol documents the contract for type checkers. A case with open
inlets/outlets sets `OPEN_BOUNDARY = True` to exempt it from the
mass-conservation assertion; `poiseuille` cannot use the flag (openness
depends on `Config.driver` at runtime) and is covered by
`test_poiseuille_modes` instead.

## The runner contract

`run_case(case, cfg)` (in `lbm_ai/runner.py`, the single time loop) builds
the simulation via `case.build(cfg)`, steps it, logs `case.diagnostics(sim)`
at step 0, every `cfg.log_every` steps and the final step (logged even when
off the cadence), captures `case.snapshot(sim)` at step 0, every
`cfg.snapshot_every` steps and the final step, and writes
`<outdir>/<YYYYmmdd-HHMMSS>/{history.csv, config.json, final.npz}` (plus
PNGs via `case.finalize` when `--plot` is given). The output directory name
gets a `-1`, `-2`, ... suffix if the path already exists. `history.csv` is
written by `csv.DictWriter` with the first logged row's keys as the
fieldnames and `writeheader()` called, so the first line is the header:
`step` first, then the diagnostics names; one data row per logged step.
`snapshots.npz` is written only when the case actually produced snapshots;
snapshots are buffered in RAM for the whole run and written once at the
end. Integer log values print as plain integers, floats in scientific
notation. Every logged row is also echoed to stdout as one line of
space-separated `key=value` pairs, and at the end of a run `run_case` prints
`outputs written to <outdir>` so the output location is always reported.

## The CLI

`python run.py <case> [--set KEY=VALUE ...] [--plot]`; also
`python -m lbm_ai.cli ...` and the installed `lbm-run ...` script. The
`case` positional is optional only for `--list`, which prints every
registered case (sorted) and, for each, its `Config` fields with their type
annotations and default values (the same fields `--set` accepts), then
exits 0; giving neither a case name nor `--list` is an error. Each
`--set KEY=VALUE` is validated against the case's `Config` fields: unknown
keys exit with an error listing the valid ones, and the value is coerced to
the field's type annotation — `bool` accepts `1/true/yes/on`
(case-insensitive) as true and anything else as false, `int`/`float` are
parsed, `Optional[X]` additionally accepts `none`/`null` as `None` (then
coerces to `X`), and anything else is kept as the raw string; an
unparseable value exits with an error. `--set plot=...` is rejected with
"use the --plot flag instead of --set plot=...". This is why
`rho_in`/`rho_out` are annotated `float | None`: the `Optional` branch is
what lets the CLI map `none`/`null` to `None`.

## Extension points

The two keyword injection points after `force` are the framework's
extension mechanism:

- `lattice=`: a frozen `Lattice` bundle (`c`, `w`, `opp`) from
  `lbm_ai/lattices.py`; every core operator takes `lattice=` with D2Q9 as
  the default. Note that injection is not yet end-to-end:
  `boundaries.py` and the 2D grid/viscosity implementation are D2Q9-only.
- `collide=`: the collision operator, with the contract
  `collide(f, tau, force=None, lattice=D2Q9) -> f_post`; BGK is the
  default, and an MRT operator could slot in here without touching the
  architecture.

## Tests and CI

`python -m pytest -q` runs the suite (the README lists what each test file
covers). CI (`.github/workflows/tests.yml`) runs it on Python
3.10/3.11/3.12/3.13 with a pinned NumPy (`numpy==2.2.6`, no matplotlib),
plus one `pytest-plot` job on 3.12 that installs matplotlib so
`tests/test_plotting.py` executes, followed by a tiny `--plot` run of
`experiment` through the CLI that checks PNGs are written.
