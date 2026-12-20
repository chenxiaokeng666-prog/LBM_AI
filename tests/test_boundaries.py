"""Tests for boundary conditions on boolean masks: shape checks, half-way
bounce-back reconstruction, half-way specular reflection, Zou-He moment identities."""

import numpy as np
import pytest

from lbm_ai.boundaries import (BCs_check_mask, BCs_free_slip, BCs_no_slip,
                               BCs_outflow_convective, BCs_outflow_zero_gradient,
                               BCs_periodic, BCs_pressure_zou_he, BCs_velocity_zou_he)
from lbm_ai.core import macroscopic_observables
from lbm_ai.simulation import Simulation


def test_check_mask_wrong_shape_raises():
    """A mask whose shape does not match the spatial shape of f is rejected."""
    f = np.zeros((9, 8, 8))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((7, 8), dtype=bool))
    with pytest.raises(ValueError):
        BCs_check_mask(f, np.zeros((8, 8, 1), dtype=bool))


def test_no_slip_half_way_bounce_back():
    """Half-way bounce-back: wall-facing populations at boundary fluid nodes are
    refilled from the same node's post-collision outgoing populations (no
    tangential shift); everything streamed from a fluid node is untouched.
    Neighbour detection is wrap-aware: a fluid node whose diagonal source sits
    on a solid node through the periodic wrap receives the bounced population."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(9, 8, 8)) + 5.0       # streamed state (garbage where it came from solids)
    f_post = rng.normal(size=(9, 8, 8)) + 5.0  # post-collision, pre-streaming state
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True                          # no-slip bottom wall row
    mask[-1, :] = True                         # no-slip top wall row
    g = BCs_no_slip(f, f_post, mask)
    # populations sent toward the bottom wall return to the same node, opposite direction
    assert np.allclose(g[2, 1, :], f_post[4, 1, :])  # f_2 at row 1 <- f_4 sent down by row 1
    assert np.allclose(g[5, 1, :], f_post[7, 1, :])  # f_5 at row 1 <- f_7 sent down-left by row 1
    assert np.allclose(g[6, 1, :], f_post[8, 1, :])  # f_6 at row 1 <- f_8 sent down-right by row 1
    # mirrored relations at the top boundary fluid row
    assert np.allclose(g[4, -2, :], f_post[2, -2, :])  # f_4 at row ny-2 <- f_2 sent up by row ny-2
    assert np.allclose(g[7, -2, :], f_post[5, -2, :])  # f_7 at row ny-2 <- f_5 sent up-right
    assert np.allclose(g[8, -2, :], f_post[6, -2, :])  # f_8 at row ny-2 <- f_6 sent up-left
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask], f[:, mask])
    assert np.array_equal(g[:, 2:-2, :], f[:, 2:-2, :])
    # only the wall-facing populations at the boundary fluid nodes differ from f
    changed = (g != f) & ~mask[None, :, :]
    assert changed.sum() == 6 * 8  # exactly f_2/f_5/f_6 at row 1 and f_4/f_7/f_8 at row ny-2


def test_free_slip_half_way_specular_reflection():
    """Half-way specular reflection: the normal velocity component reverses, the
    tangential component is preserved, so diagonal populations return to the
    neighbouring node shifted along the wall (periodic wrap in x)."""
    rng = np.random.default_rng(2)
    f = rng.normal(size=(9, 8, 8))             # streamed state (garbage where it came from solids)
    f_post = rng.normal(size=(9, 8, 8))        # post-collision, pre-streaming state

    # y-normal (top/bottom) walls: mask constant along x
    mask_y = np.zeros((8, 8), dtype=bool)
    mask_y[0, :] = True                        # bottom wall row
    mask_y[-1, :] = True                       # top wall row
    g = BCs_free_slip(f, f_post, mask_y)
    below, above = 1, -2                       # boundary fluid rows next to each wall
    assert np.allclose(g[2, below], f_post[4, below])                        # (0,-1) <- (0,+1), same node
    assert np.allclose(g[5, below], np.roll(f_post[8], 1, axis=1)[below])    # (1,-1) <- (1,+1) from x - 1
    assert np.allclose(g[6, below], np.roll(f_post[7], -1, axis=1)[below])   # (-1,-1) <- (-1,+1) from x + 1
    assert np.allclose(g[4, above], f_post[2, above])                        # (0,+1) <- (0,-1), same node
    assert np.allclose(g[7, above], np.roll(f_post[6], -1, axis=1)[above])  # (-1,+1) <- (-1,-1) from x + 1
    assert np.allclose(g[8, above], np.roll(f_post[5], 1, axis=1)[above])   # (1,+1) <- (1,-1) from x - 1
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask_y], f[:, mask_y])
    assert np.array_equal(g[:, 2:-2, :], f[:, 2:-2, :])
    # only the wall-facing populations at the boundary fluid nodes differ from f
    changed = (g != f) & ~mask_y[None, :, :]
    assert changed.sum() == 6 * 8

    # x-normal (left/right) walls: mask constant along y
    mask_x = np.zeros((8, 8), dtype=bool)
    mask_x[:, 0] = True                        # left wall column
    mask_x[:, -1] = True                       # right wall column
    g = BCs_free_slip(f, f_post, mask_x)
    left, right = 1, -2                         # boundary fluid columns next to each wall
    assert np.allclose(g[1, :, left], f_post[3, :, left])                        # (+1,0) <- (-1,0), same node
    assert np.allclose(g[5, :, left], np.roll(f_post[6], 1, axis=0)[:, left])   # (+1,+1) <- (-1,+1) from y - 1
    assert np.allclose(g[8, :, left], np.roll(f_post[7], -1, axis=0)[:, left])  # (+1,-1) <- (-1,-1) from y + 1
    assert np.allclose(g[3, :, right], f_post[1, :, right])                      # (-1,0) <- (+1,0), same node
    assert np.allclose(g[6, :, right], np.roll(f_post[5], 1, axis=0)[:, right])  # (-1,+1) <- (+1,+1) from y - 1
    assert np.allclose(g[7, :, right], np.roll(f_post[8], -1, axis=0)[:, right]) # (-1,-1) <- (+1,-1) from y + 1
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask_x], f[:, mask_x])
    assert np.array_equal(g[:, :, 2:-2], f[:, :, 2:-2])
    changed = (g != f) & ~mask_x[None, :, :]
    assert changed.sum() == 6 * 8


def test_free_slip_non_axis_aligned_mask_raises():
    """Non-axis-aligned free-slip masks are rejected."""
    f = np.zeros((9, 8, 8))
    f_post = np.zeros((9, 8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = True
    mask[5, 6] = True  # scattered cells: constant along neither axis
    with pytest.raises(ValueError):
        BCs_free_slip(f, f_post, mask)


@pytest.mark.parametrize("side", ["left", "right"])
def test_zou_he_velocity_prescribes_u_moments(side):
    """On a synthetic non-equilibrium field the Zou-He velocity closure reproduces
    the prescribed (u_x, u_y) from the macroscopic moments to machine precision:
    the mass identity fixes rho given u_x, and the diagonal closure satisfies the
    y-momentum identity."""
    rng = np.random.default_rng(4)
    f = rng.uniform(0.05, 1.0, size=(9, 6, 8))  # arbitrary non-equilibrium state
    mask = np.zeros((6, 8), dtype=bool)
    mask[:, 0 if side == "left" else -1] = True  # one-node strip on the edge
    col = 1 if side == "left" else 6  # the fluid column the BC acts on
    g = BCs_velocity_zou_he((0.03, 0.01))(f, f.copy(), mask)
    _, u = macroscopic_observables(g)
    assert np.max(np.abs(u[0, :, col] - 0.03)) < 1e-12  # prescribed u_x, exactly
    assert np.max(np.abs(u[1, :, col] - 0.01)) < 1e-12  # prescribed u_y, exactly


@pytest.mark.parametrize("side", ["left", "right"])
def test_zou_he_pressure_prescribes_rho_and_zero_tangential_velocity(side):
    """On a synthetic non-equilibrium field the Zou-He pressure closure reproduces
    the prescribed rho exactly and enforces the zero-tangential-velocity contract
    u_y = 0 exactly: the diagonals close from the mass and y-momentum identities.
    (An opposite-pair closure f5 = f6 + rho*u_x/6 conserved rho but left
    |u_y| ~ 0.06 on this kind of field, biasing the pressure-driven channel.)"""
    rng = np.random.default_rng(5)
    f = rng.uniform(0.05, 1.0, size=(9, 6, 8))  # arbitrary non-equilibrium state
    mask = np.zeros((6, 8), dtype=bool)
    mask[:, 0 if side == "left" else -1] = True  # one-node strip on the edge
    col = 1 if side == "left" else 6  # the fluid column the BC acts on
    g = BCs_pressure_zou_he(1.3)(f, f.copy(), mask)
    rho, u = macroscopic_observables(g)
    assert np.max(np.abs(rho[:, col] - 1.3)) < 1e-12  # prescribed rho, exactly
    assert np.max(np.abs(u[1, :, col])) < 1e-12  # zero tangential velocity, exactly


def test_overlapping_no_slip_masks_union_isolation():
    """Two overlapping no-slip masks — an interior bar segment and a disk intersecting it —
    each with its own BCs_no_slip entry in sim.boundaries, both kept clear of the domain edges
    so BCs_periodic's solid-edge refill exception cannot apply. The union-solid write contract
    is asserted directly: after each hook, every solid node's populations still equal its
    post-streaming values, so a hook writing into the other mask's solids fails the test.
    Fluid-only mass conservation is the secondary check."""
    def union_isolated(bc):
        """Wrap a wall hook: fail unless it left every union-solid node unchanged."""
        def wrapped(f, f_post, mask, solid=None):
            g = bc(f, f_post, mask, solid)             # the wrapped hook's post-boundary state
            assert np.array_equal(g[:, solid], f[:, solid])  # solid nodes keep their pre-hook (post-streaming) values
            return g                                  # pass the hook's output through unchanged
        return wrapped                                 # closure capturing the wrapped hook
    nx, ny = 24, 16                                   # small grid keeps the run cheap
    sim = Simulation(nx, ny, 0.8, rho=1.0)            # moderate viscosity for a stable run
    mask_bar = np.zeros((ny, nx), dtype=bool)         # interior horizontal bar mask
    mask_bar[ny // 2, 4:-4] = True                    # bar segment clear of every domain edge
    x = np.arange(nx)[None, :]                        # (1, nx) column indices
    y = np.arange(ny)[:, None]                        # (ny, 1) row indices
    cx, cy, radius = nx // 3, ny // 2, 3.0            # disk centred on the bar: breaks x-mirror symmetry
    mask_disk = (x - cx) ** 2 + (y - cy) ** 2 < radius ** 2  # disk dips into the bar segment
    sim.boundaries = [(np.zeros((ny, nx), dtype=bool), BCs_periodic)]  # periodic hook first: its refill reproduces the old wrapped streaming
    sim.boundaries += [(mask_bar, union_isolated(BCs_no_slip)), (mask_disk, union_isolated(BCs_no_slip))]  # one isolation-checked no-slip hook per mask
    u = np.zeros((2, ny, nx))                         # initial velocity field, shape (2, ny, nx)
    u[0] = 0.05                                       # small uniform stream in x
    sim.initialize(1.0, u)                            # uniform density with a small velocity
    mass0 = float(macroscopic_observables(sim.f)[0][~sim.solid].sum())  # fluid-only mass: solid parked values excluded by design
    sim.run(300)                                      # long run: every step re-checks the write isolation
    mass1 = float(macroscopic_observables(sim.f)[0][~sim.solid].sum())  # fluid-only mass after the run
    assert abs(mass1 - mass0) <= 1e-12 * mass0        # fluid-only mass conserved to machine precision


def test_mixed_walls_with_periodic_x_conserve_mass():
    """Regression: a periodic-x domain with a no-slip bottom wall and a separate
    free-slip top wall, plain hooks plus the periodic hook entry (all-False mask).
    The corner fluid nodes where a wall meets the periodic wrap must see the solid
    through the wrap and reflect, and no hook may write into the other hook's solid
    row; fluid-only mass is conserved only when both contracts hold."""
    nx, ny = 24, 16                                   # small grid keeps the run cheap
    sim = Simulation(nx, ny, 0.8, rho=1.0)            # moderate viscosity for a stable run
    mask_bottom = np.zeros((ny, nx), dtype=bool)      # no-slip bottom wall mask
    mask_bottom[0, :] = True                          # the whole bottom row is solid
    mask_top = np.zeros((ny, nx), dtype=bool)        # free-slip top wall mask, separate entry
    mask_top[-1, :] = True                            # the whole top row is solid
    sim.boundaries = [(np.zeros((ny, nx), dtype=bool), BCs_periodic)]  # periodic hook first: its refill reproduces the old wrapped streaming
    sim.boundaries += [(mask_bottom, BCs_no_slip), (mask_top, BCs_free_slip)]  # plain wall hooks after the refill, overwriting their targets
    u = np.zeros((2, ny, nx))                         # initial velocity field, shape (2, ny, nx)
    u[0] = 0.05                                       # small uniform stream in x
    sim.initialize(1.0, u)                            # uniform density with a small velocity
    mass0 = float(macroscopic_observables(sim.f)[0][~sim.solid].sum())  # fluid-only mass: solid parked values excluded by design
    sim.run(300)                                      # long run so any mass drift accumulates
    mass1 = float(macroscopic_observables(sim.f)[0][~sim.solid].sum())  # fluid-only mass after the run
    assert abs(mass1 - mass0) <= 1e-12 * mass0        # fluid-only mass conserved to machine precision


def test_outflow_rejects_narrow_grid_width():
    """Outflow BCs must raise ValueError when nx=2 puts interior_col out of bounds or on the solid strip."""
    f = np.ones((9, 4, 2))
    f_post = np.ones((9, 4, 2))
    left_mask = np.zeros((4, 2), dtype=bool)
    left_mask[:, 0] = True
    right_mask = np.zeros((4, 2), dtype=bool)
    right_mask[:, -1] = True

    for mask in (left_mask, right_mask):
        with pytest.raises(ValueError, match="too narrow"):
            BCs_outflow_zero_gradient(f, f_post, mask)
        with pytest.raises(ValueError, match="too narrow"):
            BCs_outflow_convective()(f, f_post, mask)


def test_outflow_rejects_solid_interior_column_at_nx3():
    """When nx=3 and the opposite edge is also solid in the union mask, interior_col is solid."""
    f = np.ones((9, 4, 3))
    f_post = np.ones((9, 4, 3))
    left_mask = np.zeros((4, 3), dtype=bool)
    left_mask[:, 0] = True
    union_solid = left_mask.copy()
    union_solid[:, 2] = True

    with pytest.raises(ValueError, match="interior column"):
        BCs_outflow_zero_gradient(f, f_post, left_mask, solid=union_solid)
    with pytest.raises(ValueError, match="interior column"):
        BCs_outflow_convective()(f, f_post, left_mask, solid=union_solid)


def test_outflow_allows_valid_nx3_grid():
    """nx=3 with a single edge strip has a distinct fluid interior column and should succeed."""
    f = np.ones((9, 4, 3))
    f_post = np.ones((9, 4, 3))
    left_mask = np.zeros((4, 3), dtype=bool)
    left_mask[:, 0] = True
    right_mask = np.zeros((4, 3), dtype=bool)
    right_mask[:, -1] = True

    g_left = BCs_outflow_zero_gradient(f, f_post, left_mask)
    g_right = BCs_outflow_zero_gradient(f, f_post, right_mask)
    assert g_left.shape == f.shape
    assert g_right.shape == f.shape


def test_convective_outflow_reset_reproduces_fresh_run():
    """Calling bc.reset() clears previous-step slices so re-running matches a fresh hook."""
    from lbm_ai.boundaries import BCs_no_slip, BCs_outflow_convective, BCs_velocity_zou_he
    from lbm_ai.simulation import Simulation

    nx, ny, tau = 16, 10, 0.8
    walls = np.zeros((ny, nx), dtype=bool)
    walls[0, :] = True
    walls[-1, :] = True
    inlet = np.zeros((ny, nx), dtype=bool)
    inlet[:, 0] = True
    outlet = np.zeros((ny, nx), dtype=bool)
    outlet[:, -1] = True

    def run_with(bc_out):
        sim = Simulation(nx, ny, tau)
        sim.boundaries = [
            (walls, BCs_no_slip),
            (inlet, BCs_velocity_zou_he((0.05, 0.0))),
            (outlet, bc_out),
        ]
        sim.initialize(1.0, np.zeros((2, ny, nx)))
        for _ in range(5):
            sim.step()
        return sim.f.copy()

    reused = BCs_outflow_convective()
    first = run_with(reused)
    reused.reset()
    fresh = run_with(BCs_outflow_convective())
    second = run_with(reused)
    np.testing.assert_array_equal(first, fresh)
    np.testing.assert_array_equal(second, fresh)


# --- Issue #33: direct tests for the outflow schemes and the _edge_strip checks ---


def _strip(ny, nx, side):
    m = np.zeros((ny, nx), dtype=bool)
    m[:, 0 if side == "left" else -1] = True
    return m


def _distinct_state(ny=5, nx=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 1.5, size=(9, ny, nx))


UNKNOWNS = {"left": (1, 5, 8), "right": (3, 6, 7)}


def _cols(side, nx):
    """(strip column, BC column, interior column) for a strip on `side`."""
    return (0, 1, 2) if side == "left" else (nx - 1, nx - 2, nx - 3)




@pytest.mark.parametrize("side", ["left", "right"])
def test_zero_gradient_outflow_copies_interior_unknowns_only(side):
    """Unknown populations at the BC column are copied from the interior column;
    every other population and every other column is left as streamed."""
    ny, nx = 5, 8
    f = _distinct_state(ny, nx)
    f_post = f + 100.0  # the scheme reads f, never f_post
    g = BCs_outflow_zero_gradient(f, f_post, _strip(ny, nx, side))
    _, bc_col, interior_col = _cols(side, nx)
    expected = f.copy()
    for i in UNKNOWNS[side]:
        expected[i, :, bc_col] = f[i, :, interior_col]
    np.testing.assert_array_equal(g, expected)
    assert not np.shares_memory(g, f)


@pytest.mark.parametrize("side", ["left", "right"])
def test_zero_gradient_outflow_skips_rows_solid_in_the_union(side):
    """Rows that are solid through another (wall) mask in the union keep the
    streamed value instead of receiving the interior copy."""
    ny, nx = 5, 8
    f = _distinct_state(ny, nx, seed=1)
    mask = _strip(ny, nx, side)
    solid = mask.copy()
    solid[0, :] = True
    solid[-1, :] = True
    g = BCs_outflow_zero_gradient(f, f, mask, solid=solid)
    _, bc_col, interior_col = _cols(side, nx)
    for i in UNKNOWNS[side]:
        np.testing.assert_array_equal(g[i, 1:-1, bc_col], f[i, 1:-1, interior_col])
        np.testing.assert_array_equal(g[i, [0, -1], bc_col], f[i, [0, -1], bc_col])


@pytest.mark.parametrize("side", ["left", "right"])
def test_convective_outflow_first_call_falls_back_to_zero_gradient(side):
    ny, nx = 5, 8
    f = _distinct_state(ny, nx, seed=2)
    mask = _strip(ny, nx, side)
    conv = BCs_outflow_convective(U_c=0.3)(f, f, mask)
    zg = BCs_outflow_zero_gradient(f, f, mask)
    np.testing.assert_array_equal(conv, zg)


@pytest.mark.parametrize("side", ["left", "right"])
def test_convective_outflow_reuses_previous_step_state(side):
    """Second call: f_new = f_prev[bc] - U_c * (f_prev[bc] - f_prev[interior]),
    where the previous BC slice is what the first call wrote (the zero-gradient copy)."""
    ny, nx = 5, 8
    uc = 0.4
    mask = _strip(ny, nx, side)
    bc = BCs_outflow_convective(U_c=uc)
    f1 = _distinct_state(ny, nx, seed=3)
    f2 = _distinct_state(ny, nx, seed=4)
    bc(f1, f1, mask)
    g2 = bc(f2, f2, mask)
    _, bc_col, interior_col = _cols(side, nx)
    expected = f2.copy()
    for i in UNKNOWNS[side]:
        prev_bc = f1[i, :, interior_col]  # first call copied the interior column
        prev_int = f1[i, :, interior_col]
        expected[i, :, bc_col] = prev_bc - uc * (prev_bc - prev_int)
    np.testing.assert_array_equal(g2, expected)

    # A third call uses the second call's stored slices, not the first call's.
    f3 = _distinct_state(ny, nx, seed=5)
    g3 = bc(f3, f3, mask)
    expected3 = f3.copy()
    for k, i in enumerate(UNKNOWNS[side]):
        prev_bc = expected[i, :, bc_col]
        prev_int = f2[i, :, interior_col]
        expected3[i, :, bc_col] = prev_bc - uc * (prev_bc - prev_int)
    np.testing.assert_array_equal(g3, expected3)

    # After reset() the next call is a first call again.
    bc.reset()
    np.testing.assert_array_equal(bc(f3, f3, mask), BCs_outflow_zero_gradient(f3, f3, mask))


def test_convective_outflow_clamps_convection_velocity():
    """|U_c| > 1 is clamped to 1 for explicit upwind stability."""
    ny, nx = 5, 8
    mask = _strip(ny, nx, "right")
    f1 = _distinct_state(ny, nx, seed=6)
    f2 = _distinct_state(ny, nx, seed=7)
    big = BCs_outflow_convective(U_c=5.0)
    one = BCs_outflow_convective(U_c=1.0)
    big(f1, f1, mask)
    one(f1, f1, mask)
    np.testing.assert_array_equal(big(f2, f2, mask), one(f2, f2, mask))


def _bad_masks():
    ny, nx = 4, 6
    varying = _strip(ny, nx, "left")
    varying[0, 0] = False                       # not constant along y
    neither = np.zeros((ny, nx), dtype=bool)     # touches no x-edge
    both = _strip(ny, nx, "left") | _strip(ny, nx, "right")
    thick_left = _strip(ny, nx, "left")
    thick_left[:, 1] = True
    thick_right = _strip(ny, nx, "right")
    thick_right[:, -2] = True
    return {
        "not constant along y": (varying, "constant along y"),
        "no edge": (neither, "exactly one x-edge"),
        "both edges": (both, "exactly one x-edge"),
        "thick left": (thick_left, "one node thick"),
        "thick right": (thick_right, "one node thick"),
    }


@pytest.mark.parametrize("scheme", ["zou_he_velocity", "zou_he_pressure", "zero_gradient", "convective"])
@pytest.mark.parametrize("case", list(_bad_masks()))
def test_edge_strip_validation_errors(scheme, case):
    mask, msg = _bad_masks()[case]
    f = np.ones((9,) + mask.shape)
    bc = {
        "zou_he_velocity": BCs_velocity_zou_he((0.05, 0.0)),
        "zou_he_pressure": BCs_pressure_zou_he(1.0),
        "zero_gradient": BCs_outflow_zero_gradient,
        "convective": BCs_outflow_convective(),
    }[scheme]
    with pytest.raises(ValueError, match=msg):
        bc(f, f, mask)


@pytest.mark.parametrize("bc", [BCs_velocity_zou_he((0.05, 0.0)), BCs_outflow_zero_gradient])
def test_edge_strip_rejects_grid_narrower_than_two(bc):
    f = np.ones((9, 3, 1))
    with pytest.raises(ValueError, match="too narrow"):
        bc(f, f, np.ones((3, 1), dtype=bool))
