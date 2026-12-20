"""Simulation driver: one step = collide -> stream -> boundaries."""
from typing import Callable

import numpy as np

from .core import collision_operator_BGK, equilibrium, macroscopic_observables, streaming_operator
from .boundaries import BCs_no_slip_exact_mass
from .lattices import D2Q9


class Simulation:
    """2D simulation on an (nx, ny) grid; f has shape (Q, ny, nx).
    The lattice is injectable via lattice= (D2Q9 by default); only the
    population count, velocity-component count, and force shape derive from it.
    The collision operator is injectable via collide= (contract:
    collide(f, tau, force=None, lattice=D2Q9) -> f_post), with
    collision_operator_BGK as the default. One step = collide -> stream ->
    boundaries, with boundary conditions applied after streaming: each hook
    receives its own mask and the union solid mask and writes only to nodes
    that are fluid in that union."""

    def __init__(self, nx, ny, tau, rho=1.0, force=None, lattice=D2Q9,
                 collide=collision_operator_BGK):  # collision operator, BGK by default
        """Init with uniform density rho at rest; force is an optional (D, ny, nx) body force."""
        if not (isinstance(nx, (int, np.integer)) and isinstance(ny, (int, np.integer))) \
                or nx <= 0 or ny <= 0:
            raise ValueError(f"nx and ny must be positive integers, got ({nx}, {ny})")
        if not np.isscalar(tau) or tau <= 0.5:
            raise ValueError(f"tau must be a scalar > 0.5 so nu = (tau - 0.5)/3 > 0, got {tau}")
        if not np.isscalar(rho) or rho <= 0.0:
            raise ValueError(f"rho must be a positive scalar, got {rho}")
        self.nx, self.ny, self.tau, self.rho = int(nx), int(ny), float(tau), float(rho)
        self.lattice = lattice                                  # injectable quadrature, D2Q9 by default
        D = lattice.c.shape[1]                                 # spatial dimensions of the lattice
        if force is None:
            self.force = np.zeros((D, ny, nx))                  # default zero force with D components
        else:
            force = np.asarray(force, dtype=float)
            if force.shape != (D, ny, nx):                      # force must match the lattice's component count
                raise ValueError(f"force must have shape ({D}, {ny}, {nx}), got {force.shape}")
            self.force = force
        if not callable(collide):                                # the operator must be callable
            raise ValueError(f"collide must be callable, got {collide!r}")
        self.collide = collide                                   # contract: collide(f, tau, force=None, lattice=D2Q9) -> f_post
        self.wall = np.zeros((ny, nx), dtype=bool)
        # list of (mask, bc) pairs applied in order after streaming; default exact-mass no-slip on the wall mask;
        # each hook receives its own mask and the union solid mask: bc(f, f_post, mask, solid) -> g
        self.boundaries: list[tuple[np.ndarray, Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]]] = [
            (self.wall, BCs_no_slip_exact_mass)
        ]
        self.f = equilibrium(self.rho, np.zeros((D, ny, nx)), lattice=self.lattice)  # f starts at rest

    @property
    def nu(self):
        """Kinematic viscosity nu = (tau - 0.5)/3."""
        return (self.tau - 0.5) / 3.0

    def _solid(self):
        """Union of all boundary masks: the solid nodes excluded from collision and scalar diagnostics."""
        solid = np.zeros((self.ny, self.nx), dtype=bool)  # union of all boundary masks, empty start
        for mask, _ in self.boundaries:                   # collect solid nodes from every boundary entry
            solid |= mask                                 # merge each mask into the union (in-place masks work)
        return solid                                      # boolean (ny, nx) grid of solid nodes

    def initialize(self, rho, u):
        """Set f = equilibrium(rho, u); rho and u may be scalars or fields
        (u of shape (2, ny, nx))."""
        self.f = equilibrium(rho, u, lattice=self.lattice)

    def step(self):
        """One time step: BGK collide (with force) everywhere, revert to the
        pre-collision state at the solid nodes (the union of all boundary masks),
        stream (periodic np.roll), then apply each (mask, bc) boundary hook in
        order, passing the union solid mask so each hook writes only to
        union-fluid nodes."""
        solid = self._solid()                                 # union of all boundary masks
        f_post = self.collide(self.f, self.tau, force=self.force, lattice=self.lattice)  # collide (and force) everywhere first
        # Solid nodes are not collided: their populations never influence the fluid, because every
        # population that streams from a solid node into a fluid node is overwritten by the boundary hooks below.
        f_post[:, solid] = self.f[:, solid]                   # undo collision+forcing at solid nodes
        self.f = streaming_operator(f_post, lattice=self.lattice)  # stream (periodic np.roll)
        for mask, bc in self.boundaries:                      # post-streaming boundary hooks
            self.f = bc(self.f, f_post, mask, solid)          # hooks receive the union solid mask and write only to union-fluid nodes

    def run(self, n_steps):
        """Advance the simulation by n_steps time steps."""
        for _ in range(n_steps):
            self.step()

    def flow_observables(self):
        """Return (rho, u, max |u|, mean u_x); the scalar diagnostics exclude solid
        nodes (the union of all boundary masks), which carry non-physical populations."""
        rho, u = macroscopic_observables(self.f, lattice=self.lattice)  # full fields, as before
        solid = self._solid()                                 # union of all boundary masks
        fluid = ~solid                                        # fluid nodes = everything else
        speed = np.sqrt(np.sum(u * u, axis=0))               # speed field over the full grid
        return rho, u, float(np.max(speed[fluid])), float(np.mean(u[0][fluid]))
