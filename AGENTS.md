# AGENTS.md

Instructions for AI coding agents working in this repository.
These rules are mandatory; exceptions only by explicit instruction from the owner.
Human contributors may ignore this file.

## Project

LBM_AI is a pure-NumPy 2D lattice Boltzmann framework (D2Q9 lattice, BGK collision,
package `lbm-ai`, MIT, Python >= 3.10, matplotlib optional). The goal is a flexible
playground for exploring LBM: a minimal, reusable core (equilibrium, collision,
streaming, macroscopic observables) that can be freely combined with different
lattices, collision operators, and boundary conditions. Flow scenarios live in
interchangeable case modules driven by a single runner and CLI, so experiments can
be added without touching core physics.

## Repository layout

- `lbm_ai/core.py`: equilibrium, BGK collision, plain-shift streaming (no wrap),
  macroscopic observables
- `lbm_ai/lattices.py`: the `Lattice` bundle + `D2Q9`
- `lbm_ai/boundaries.py`: all boundary schemes (no-slip, free-slip, periodic,
  Zou-He velocity/pressure, outflow) + the shared mask validator
- `lbm_ai/simulation.py`: `Simulation` with injectable `lattice=` and `collide=`
- `lbm_ai/runner.py`: the single time loop `run_case()`; writes history/config/
  final snapshots to a timestamped outdir
- `lbm_ai/plotting.py`: lazy-matplotlib plot helpers
- `lbm_ai/cli.py`: `python run.py <case> --set KEY=VALUE [--plot]`
- `lbm_ai/cases/`: the `CASES` registry (seven case modules), `base.CaseConfig`
  + `Case` Protocol + `validate_case`, `fields.py` (periodic physics helpers)
- `tests/`: pytest suite (CI: Python 3.11/3.12/3.13, NumPy pinned)
- `scripts/scan_tg_tau.py`: taylor_green tau scan

## Fixed architecture

The overall structure (core / simulation / runner / cases / CLI) is fixed.
The step order is fixed: collide everywhere, revert solid nodes to their
pre-collision state, stream (plain in-domain shift, no wrap), then boundaries.
Boundary hooks act after streaming, on fluid nodes adjacent to boolean solid
masks, with the contract `bc(f, f_post, mask, solid)`; hooks write only
union-fluid nodes. Solid nodes are the union of all boundary masks.

## Coding rules

1. **Do not rename variables.** Existing names are part of the API.
2. **Keep changes minimal.** Every edit focuses narrowly on the task at hand;
   no drive-by refactors.
3. **Comment every line.** Each line carries a short one-line comment
   explaining its purpose or mechanism, independent of the current configuration.
4. **Comments must never reference hardcoded numbers.** Parameter values, grid
   sizes, step counts and tolerances can change at any time; describe the meaning
   and role of a parameter instead of quoting values.
5. **Structural consistency across variants.** Implementations of the same
   concept (collision operators, dimensions, case modules) mirror each other's
   structure.
6. **Keep the test suite light and minimal.** It should consist of a few tests
   checking the most relevant properties. Tests always come from real scenarios,
   and are never adapted to fix the outcome.
7. **Be concise, not cryptic.** Code is as short as possible while readable.
8. **Do not change the core structure** (see "Fixed architecture").
9. **Report mistakes and potential improvements** to the user rather than fixing
   them, unless the fix is explicitly part of the task.
10. **Exceptions only by explicit instruction.** If in doubt whether a rule
    applies, ask first.

## Conventions

- **Masks:** wall masks are arbitrary boolean solids; Zou-He/outflow masks are
  one-node-thick solid strips flush with exactly one x-edge. x-normal only.
- **BC list ordering matters:** hooks apply in order; where two masks hit the
  same node, the last BC applied wins, so walls are listed before Zou-He/outflow,
  and the `BCs_periodic` entry is listed first.
- **Mass is fluid-only everywhere:** the `mass` diagnostic and all mass
  assertions count fluid nodes only; solid parked values are non-physical by
  convention; global mass is asserted nowhere.
- **Plain hooks vs factories:** `BCs_no_slip`, `BCs_free_slip`, `BCs_periodic`,
  etc. are plain functions; `BCs_velocity_zou_he(u)`, `BCs_pressure_zou_he(rho)`,
  `BCs_outflow_convective(U_c=None)` are factories returning closures.
- **Import surface:** only `BCs_check_mask`, `BCs_no_slip`, `BCs_free_slip` are
  re-exported from `lbm_ai/__init__.py`; import the rest from `lbm_ai.boundaries`.
- **Runner contract:** `run_case` first calls `validate_case`; `finalize` runs
  only when `plot=True`; per-case default parameters live in each case's
  `Config`, which is the source of truth.
