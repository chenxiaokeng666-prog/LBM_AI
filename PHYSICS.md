# Physics and mathematics of LBM_AI

The theory behind the implemented solver: what each piece of physics is and
the math it relies on. All in lattice units `dx = dt = 1`; populations `f`
have shape `(9, ny, nx)`. The code structure and contracts are documented in
[STRUCTURE.md](STRUCTURE.md).

## 1. The lattice Boltzmann equation

LBM does not solve the Navier-Stokes equations directly. It solves the
discrete Boltzmann equation for particle distribution functions `f_i(x, t)`,
the density of particles at node `x` moving with discrete velocity `c_i`.
Through a Chapman-Enskog expansion, the macroscopic incompressible
Navier-Stokes equations emerge in the low-Mach limit, with kinematic
viscosity set by the relaxation time (section 4).

One time step is **collide → stream → boundaries** (`Simulation.step()` in
`lbm_ai/simulation.py`): collide everywhere, revert the solid nodes to
their pre-collision state, stream, then apply the boundary hooks.

## 2. The D2Q9 lattice (`lbm_ai/lattices.py`)

The lattice is a frozen `Lattice` bundle of `c`, `w`, `opp`; every core
operator accepts `lattice=` with `D2Q9` as the default. (D3Q19 is a stated
aspiration, but lattice injection is not yet end-to-end: `boundaries.py`
and the 2D grid/viscosity implementation are D2Q9-only.) Nine discrete
velocities: one rest, four cardinals, four diagonals:

$$c_i \in \{(0,0), (\pm1,0), (0,\pm1), (\pm1,\pm1)\}$$

Quadrature weights chosen so the lattice reproduces the needed moments,
with lattice sound speed $c_s^2 = 1/3$:

$$w = [\tfrac{4}{9}, \tfrac{1}{9} \times 4, \tfrac{1}{36} \times 4], \qquad \sum_i w_i = 1, \qquad \sum_i w_i c_{i\alpha} c_{i\beta} = c_s^2 \delta_{\alpha\beta}$$

`opp` maps each direction to its opposite, used by bounce-back.

## 3. Macroscopic observables

Density and velocity are moments of `f`:

$$\rho = \sum_i f_i, \qquad \rho u = \sum_i f_i\, c_i \;\Rightarrow\; u = \frac{\sum_i f_i c_i}{\rho}$$

(`macroscopic_observables`; mathematically `u` is undefined at `rho = 0`.)
The scalar diagnostics `u_max` and `mean_ux` (`Simulation.flow_observables()`)
are computed over the fluid nodes only, excluding the solid nodes of all
boundary masks. The `mass` diagnostic is fluid-only too (`rho` summed over
`~solid`): solid nodes carry non-physical parked populations, global mass
is asserted nowhere, and tests and diagnostics measure the same quantity.

## 4. Equilibrium and BGK collision

The equilibrium is the second-order Hermite/Taylor expansion of the
Maxwell-Boltzmann distribution:

$$f_i^{eq} = w_i \rho \left( 1 + 3\, c_i \cdot u + 4.5\, (c_i \cdot u)^2 - 1.5\, u^2 \right)$$

(`equilibrium(rho, u)` in `core.py`; the factors 3, 4.5, 1.5 come from
$1/c_s^2 = 3$.)

The BGK (Bhatnagar-Gross-Krook) collision operator relaxes every population
toward equilibrium at a single rate `1/tau`:

$$f_i \leftarrow f_i - \frac{f_i - f_i^{eq}}{\tau}$$

Chapman-Enskog analysis of this operator gives the kinematic viscosity:

$$\nu = c_s^2 \left(\tau - \tfrac{1}{2}\right) dt = \frac{\tau - 0.5}{3} \quad (dx = dt = 1)$$

Stability requires `tau > 0.5` (enforced in the `Simulation` constructor).
The collision operator is injectable (`Simulation(..., collide=...)`,
contract `collide(f, tau, force=None, lattice=D2Q9) -> f_post`), so an MRT
operator can slot in without touching the architecture.

## 5. Streaming

After collision, each population moves one node along its velocity:

$$f_i(x + c_i\, dt,\, t + dt) = f_i(x, t)$$

Implemented as a plain in-domain shift per population
(`streaming_operator`) into a zero-initialized output: populations move
one node along `c_i` inside the domain only, and slots that would receive
from outside hold `0` until a hook fills them. Periodicity is explicit: the
`BCs_periodic` hook refills the from-outside edge slots from the wrapped
`f_post`, reproducing periodic `np.roll` streaming bitwise (asserted by
an exact-equality test on fully periodic grids).

## 6. Boundary conditions (`lbm_ai/boundaries.py`)

Boundary conditions act **after streaming, on the fluid nodes adjacent to
the boolean solid masks**: each hook reconstructs the populations that
streamed in from inside the solid. The signature is
`bc(f, f_post, mask, solid)` with `f` the post-streaming state, `f_post`
the post-collision, pre-streaming state, `mask` the hook's own solid mask
and `solid` the union of all masks. Hooks write only fluid nodes of the
union (`~solid`), so no hook can corrupt another hook's solids (asserted
directly by the overlapping-masks isolation test). `BCs_periodic`'s refill
of solid edge nodes is the one documented exception, keeping solid contents
bitwise identical to the old streaming. Wall-hook neighbour detection is
wrap-aware (`np.roll` mask lookups), safe unconditionally because the
first-step edge-coverage validation guarantees fluid nodes never sit on a
non-periodic domain edge; corner fluid nodes at a periodic wrap therefore
see the wall through the wrap and bounce back. `step()` collides the full
array, restores solid nodes to their pre-collision state, streams, then
applies the hooks in list order.

- **No-slip, half-way bounce-back** (`BCs_no_slip`): a population leaving
  a fluid node toward the wall returns to the same node with the opposite
  direction one step later, `g[opp(i)] = f_post[i]` on fluid nodes facing
  a solid in direction `i`. The effective wall plane sits half a lattice
  spacing outside the solid rows (at `y = 0.5` and `y = ny - 1.5` for full
  solid rows), so the effective channel height is `H_eff = ny - 2`.
- **Free-slip, half-way specular reflection** (`BCs_free_slip`): the normal
  velocity component reverses, the tangential component is preserved, so
  diagonal populations arrive from the neighbour shifted along the wall.
  The mask must be axis-aligned (constant along x for y-normal walls or
  along y for x-normal walls), otherwise `ValueError`.
- **Periodic (`BCs_periodic`):** an explicit plain-function hook; its list
  entry uses an all-`False` mask (it owns no solids) and is listed first.
  It fills, at domain-edge nodes, every population that would have arrived
  from outside, reading the wrapped `f_post` (both axes, corners included).
  `Simulation` validates on the first `step()` that every edge is fully
  solid in the union or covered by this hook, else `ValueError` naming the
  edge.
- `BCs_no_slip_exact_mass`: identical fluid update to `BCs_no_slip`, with
  the hook's net mass change subtracted from the solid nodes' rest
  populations (which the fluid never reads), keeping the global mass sum
  exact. Only `cylinder` uses it; under the fluid-only mass convention it
  is redundant (plain `BCs_no_slip` conserves the fluid-only mass equally
  well).
- **Open-boundary mask convention:** the Zou-He and outflow masks are
  one-node-thick solid strips, constant along y, flush with exactly one
  x-edge (column 0 or `nx-1`); the scheme acts on the adjacent fluid column
  (1 or `nx-2`), and the outflow schemes also read an interior column (2 or
  `nx-3`). Anything else raises `ValueError`; x-normal boundaries only.
- **Zou-He velocity boundary** (`BCs_velocity_zou_he(u)`, a factory
  returning a closure with the standard signature): prescribes
  `u = (u_x, u_y)` per row (scalar or length-`ny` array; a 1D `u_x` gives a
  parabolic inlet). At a left strip the unknown incoming populations are
  1, 5, 8; the density follows from the mass identity with prescribed
  `u_x`,
  $$\rho = \frac{f_0 + f_2 + f_4 + 2(f_3 + f_6 + f_7)}{1 - u_x},$$
  the streamwise unknown closes by non-equilibrium bounce-back against its
  opposite, `g_1 = f_3 + (2/3) rho u_x`, and the diagonals follow from the
  mass and y-momentum identities: with `s = f_5 + f_8` and `d = f_5 - f_8`
  solved from those, `g_5 = (s+d)/2`, `g_8 = (s-d)/2`. A right strip
  mirrors this (unknowns 3, 6, 7; `1 + u_x` in the denominator). Zou-He
  loses stability at small `tau`; the open cases default to moderate `tau`.
- **Zou-He pressure boundary** (`BCs_pressure_zou_he(rho)`, factory):
  prescribes `rho` and derives `u_x` from the mass identity; the diagonals
  close with the standard zero-`u_y` (mass + y-momentum) identities. On
  the left:
  $$g_5 = f_7 - \tfrac{1}{2}(f_2-f_4) + \tfrac{1}{6}\rho u_x, \qquad g_8 = f_6 + \tfrac{1}{2}(f_2-f_4) + \tfrac{1}{6}\rho u_x,$$
  and on the right:
  $$g_6 = f_8 - \tfrac{1}{2}(f_2-f_4) - \tfrac{1}{6}\rho u_x, \qquad g_7 = f_5 + \tfrac{1}{2}(f_2-f_4) - \tfrac{1}{6}\rho u_x.$$
  An earlier opposite-pair closure (`g_5 = f_6 + rho*u_x/6`,
  `g_8 = f_7 + rho*u_x/6`, mirrored on the right) conserved `rho` to
  machine precision but silently injected tangential momentum (up to
  `|u_y| ~ 0.06` on non-equilibrium fields), biasing the pressure-driven
  Poiseuille centerline by ~7%; the current closure carries
  machine-precision moment-identity tests and an analytic
  pressure-Poiseuille test within 2%.
- **Zero-gradient outflow** (`BCs_outflow_zero_gradient`): each unknown
  population at the boundary column is copied from the same population at
  the interior column, so whatever leaves the interior passes through
  unchanged. Adequate when the outflow is roughly aligned with the boundary
  normal.
- **Convective outflow** (`BCs_outflow_convective(U_c=None)`, factory):
  discretizes `df/dt + U_c df/dn = 0` with forward Euler in time and a
  one-sided upwind difference in space (`dt = dx = 1`), both at the
  previous step: `f_new[bc_col] = f_prev[bc_col] - U_c*(f_prev[bc_col] -
  f_prev[interior_col])`, applied only to the populations streamed in from
  the strip. `U_c` is signed, computed adaptively as the interior-column
  mean `u_x` when not given, and clamped to `|U_c| <= 1` for explicit
  upwind stability. The closure is stateful (previous-step slices kept in
  the closure); the first call falls back to the zero-gradient copy.
- **Corners:** where the boundary column meets a top/bottom wall mask, the
  two BCs target the same node; wall entries are listed before the
  Zou-He/outflow entries in `Simulation.boundaries` so the corners inherit
  the open-boundary reconstruction (the last BC applied wins). Where a wall
  meets the periodic wrap, wrap-aware detection makes the corner fluid
  nodes bounce off the wall seen through the wrap.

This post-streaming framework on `(f, f_post, mask, solid)` is ready for
further link-wise schemes (y-normal open boundaries, non-equilibrium
extrapolation, interpolated bounce-back for curved walls) as future work.
Open inlets/outlets exchange mass with the reservoir, so open cases do not
conserve mass by design.

## 7. Body forcing

A constant body force `F` enters through a shifted equilibrium velocity
inside the BGK collision:

$$u_{eq} = u + \frac{\tau F}{\rho}, \qquad f_i^{eq} = f_i^{eq}(\rho, u_{eq})$$

This scheme is first-order accurate in `F` and is applied at the fluid nodes
only (solid nodes are not collided). Each step adds momentum `F` per fluid
node. In a steady forced channel it produces the parabolic Poiseuille
profile with analytic centerline velocity:

$$u_{max} = \frac{F H_{eff}^2}{8 \nu}, \qquad H_{eff} = ny - 2$$

(the `poiseuille` case compares the measured `u_max` against this value; the
small deficit is discrete sampling of the parabola vertex at half-integer
row positions).

Channels can also be driven without a body force, through open Zou-He
boundaries (section 6). A pressure-driven channel with prescribed densities
`rho_in` (left) and `rho_out < rho_in` (right) has the analytic steady
centerline velocity

$$u_{max} = \frac{\Delta\rho\, H_{eff}^2}{24\, \rho\, \nu\, L}, \qquad L = nx - 3$$

with `L` the spacing between the two boundary columns (`poiseuille` with
`driver="pressure"`). A velocity inlet instead prescribes the parabola
directly (`driver="velocity"`, with the outlet chosen by `Config.outflow`).
Open configurations exchange mass with the reservoir, so mass is not
conserved there.

## 8. Cases

- **Poiseuille channel (`poiseuille`, selected by `Config.driver`):** one
  module covers three driving mechanisms over the same no-slip channel.
  `force` (default): periodic in x, uniform body force in x, initialized at
  the analytic parabolic profile with `H_eff = ny - 2`; the steady state
  matches `u_max = F*H_eff^2/(8*nu)`. `pressure`: no body force, driven
  purely by Zou-He pressure boundaries `rho_in` (left) and
  `rho_out < rho_in` (right); the analytic target is
  `u_max = delta_rho*H_eff^2/(24*rho*nu*L)` with `L = nx - 3` (section 7).
  `velocity`: Zou-He parabolic velocity inlet (peak `u_max`, same `H_eff`
  convention), no body force, with the right-hand outlet chosen by
  `Config.outflow` (`pressure` by default, or `convective` /
  `zero_gradient` from section 6); the checks are that the developed
  centerline equals the prescribed parabola and that the outlet does not
  distort it.
- **Cylinder (Kármán vortex street):** the forced channel with a circular
  no-slip obstacle merged into the wall mask, `BCs_no_slip_exact_mass`,
  parabolic IC plus a deterministic 1% `u_y` symmetry-breaking seed
  (grid-parity independent shedding). Diagnostics include a wake probe
  `u_y` at `(3/4 nx, ny/2)`; `finalize` estimates `Re = U*D/nu` and
  `St = f*D/U` from zero crossings of the probe trace in the developed
  window.
- **Cylinder wake, open channel (`cylinder_wake`):** the Kármán street in
  an open channel instead of a forced periodic one: uniform Zou-He velocity
  inlet `u_in`, selectable convective/zero-gradient outflow, free-slip
  top/bottom walls, circular no-slip obstacle at `(nx/4, ny/2)` plus the
  same deterministic seed. Defaults `nx=400`, `ny=128`, `tau=0.55`,
  `radius=20`, for an estimated `Re = U*D/nu ~ 240` (unmeasured);
  `finalize` estimates `St` from zero crossings of a downstream probe
  `u_y` (at `cx + 4R`, clamped inside the domain) and compares against the
  empirical circular-cylinder correlation `St = 0.212*(1 - 21.2/Re)`. The
  configured radius is used as-is (mask, probe, `D`):
  `Config.__post_init__` rejects a disk that does not fit the grid with
  `ValueError` (a disk just touching the domain edge is accepted).
- **Kelvin-Helmholtz:** fully periodic box (no walls, no force) with smooth
  counter-flowing streams
  `u_x(y) = u0*tanh(ny/(2*pi*delta) * sin(2*pi*y/ny))` (shear layers at
  `y = ny/2` and across the periodic wrap) plus a small sine seed `u_y` at
  the most amplified wavelength (mode 2); the shear layer rolls up into
  vortices.
- **Taylor-Green:** fully periodic box with the single-cell vortex
  `u_x = u0*cos(k_x x)*sin(k_y y)`, `u_y = -u0*sin(k_x x)*cos(k_y y)`,
  `k = 2*pi/n`. An exact Navier-Stokes solution that decays without
  changing shape: `u(t) = u(0)*exp(-nu*(kx^2+ky^2)*t)`, so
  `ke(t) = ke(0)*exp(-2*nu*(kx^2+ky^2)*t)`; the case compares the fitted KE
  decay rate against the analytic one.
- **Turbulence:** fully periodic box seeded with a divergence-free
  band-limited random velocity field from an FFT streamfunction (fixed RNG
  seed), driving the inverse cascade; snapshots include vorticity,
  Okubo-Weiss `W = s_n^2 + s_s^2 - omega^2`, speed, enstrophy density, and
  non-equilibrium `|f - f_eq|`.
- **Experiment (`experiment`):** playground with no validation target. A
  uniform stream `u0` plus a sinusoidal `u_y` seed over a no-slip bottom
  wall and a free-slip top wall, no body force; it reuses the turbulence
  snapshot set, including the periodic-difference diagnostics that are only
  strictly valid in a fully periodic box.

Shared periodic-field physics (vorticity, Okubo-Weiss, mass/KE/enstrophy
diagnostics via periodic central differences) lives in
`lbm_ai/cases/fields.py`. Each case only builds a `Simulation` (grid, tau,
force, wall mask, boundary list) and supplies diagnostics/snapshots; the
time loop lives solely in `runner.py`.
