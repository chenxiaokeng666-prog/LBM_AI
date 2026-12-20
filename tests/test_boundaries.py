"""Tests for boundary conditions on boolean masks: shape checks, half-way
bounce-back reconstruction, half-way specular reflection, Zou-He moment identities."""

import numpy as np
import pytest

from lbm_ai.boundaries import (BCs_check_mask, BCs_free_slip, BCs_no_slip,
                               BCs_no_slip_exact_mass, BCs_periodic, BCs_pressure_zou_he,
                               BCs_velocity_zou_he)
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
    Neighbour detection is non-periodic: a diagonal lookup whose source lies
    outside the domain finds no solid, so the corner diagonal slots stay untouched."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(9, 8, 8)) + 5.0       # streamed state (garbage where it came from solids)
    f_post = rng.normal(size=(9, 8, 8)) + 5.0  # post-collision, pre-streaming state
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :] = True                          # no-slip bottom wall row
    mask[-1, :] = True                         # no-slip top wall row
    g = BCs_no_slip(f, f_post, mask)
    # populations sent toward the bottom wall return to the same node, opposite direction
    assert np.allclose(g[2, 1, :], f_post[4, 1, :])        # f_2 at row 1 <- f_4 sent down by row 1 (full row)
    assert np.allclose(g[5, 1, 1:], f_post[7, 1, 1:])      # f_5 at row 1 <- f_7 sent down-left (interior columns)
    assert np.allclose(g[6, 1, :-1], f_post[8, 1, :-1])    # f_6 at row 1 <- f_8 sent down-right (interior columns)
    # mirrored relations at the top boundary fluid row
    assert np.allclose(g[4, -2, :], f_post[2, -2, :])      # f_4 at row ny-2 <- f_2 sent up by row ny-2 (full row)
    assert np.allclose(g[7, -2, :-1], f_post[5, -2, :-1])  # f_7 at row ny-2 <- f_5 sent up-right (interior columns)
    assert np.allclose(g[8, -2, 1:], f_post[6, -2, 1:])    # f_8 at row ny-2 <- f_6 sent up-left (interior columns)
    # corner diagonal slots keep their streamed values: the source lies outside the domain
    assert g[5, 1, 0] == f[5, 1, 0] and g[6, 1, -1] == f[6, 1, -1]
    assert g[7, -2, -1] == f[7, -2, -1] and g[8, -2, 0] == f[8, -2, 0]
    # solid nodes and interior fluid nodes are unchanged
    assert np.array_equal(g[:, mask], f[:, mask])
    assert np.array_equal(g[:, 2:-2, :], f[:, 2:-2, :])
    # only the wall-facing populations at the boundary fluid nodes differ from f
    changed = (g != f) & ~mask[None, :, :]
    assert changed.sum() == 6 * 8 - 4  # full cardinal rows plus interior diagonal columns; corners untouched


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


def test_overlapping_no_slip_masks_conserve_mass():
    """Two overlapping no-slip masks — a bottom wall row and a disk intersecting it — each with
    its own exact-mass no-slip entry in sim.boundaries. Each hook must write only to nodes that are
    fluid in the union of all masks: with own-mask targets each hook writes into the other's solid
    nodes; with union-solid targets no hook writes into any solid node. Exact-mass bookkeeping
    keeps the global mass sum exact, so the conservation assertion holds."""
    nx, ny = 24, 16                                   # small grid keeps the run cheap
    sim = Simulation(nx, ny, 0.8, rho=1.0)            # moderate viscosity for a stable run
    mask_bottom = np.zeros((ny, nx), dtype=bool)      # bottom wall row mask
    mask_bottom[0, :] = True                          # the whole bottom row is solid
    x = np.arange(nx)[None, :]                        # (1, nx) column indices
    y = np.arange(ny)[:, None]                        # (ny, 1) row indices
    cx, cy, radius = nx // 3, 2, 3.0                  # off-center disk: breaks x-mirror symmetry
    mask_disk = (x - cx) ** 2 + (y - cy) ** 2 < radius ** 2  # disk dips into the bottom wall row
    sim.boundaries = [(np.zeros((ny, nx), dtype=bool), BCs_periodic)]  # periodic hook first: its refill reproduces the old wrapped streaming
    sim.boundaries += [(mask_bottom, BCs_no_slip_exact_mass), (mask_disk, BCs_no_slip_exact_mass)]  # one exact-mass hook per mask, overwriting the refill at their targets
    u = np.zeros((2, ny, nx))                         # initial velocity field, shape (2, ny, nx)
    u[0] = 0.05                                       # small uniform stream in x
    sim.initialize(1.0, u)                            # uniform density with a small velocity
    mass0 = float(macroscopic_observables(sim.f)[0].sum())  # global mass, solid nodes included
    sim.run(300)                                      # long run so any mass drift accumulates
    mass1 = float(macroscopic_observables(sim.f)[0].sum())  # global mass after the run
    assert abs(mass1 - mass0) <= 1e-12 * mass0        # global mass conserved to machine precision
