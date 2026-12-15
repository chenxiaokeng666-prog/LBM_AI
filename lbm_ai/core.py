"""Core LBM operators (pure NumPy), parameterized by a lattice (D2Q9 by default)."""
import numpy as np

from .lattices import D2Q9

# Module-level D2Q9 defaults: the lattice every operator uses unless given another.
c, w, opp = D2Q9.c, D2Q9.w, D2Q9.opp


def equilibrium(rho, u, lattice=D2Q9):
    """Second-order equilibrium: f_eq_i = w_i rho (1 + 3 c_i.u + 4.5 (c_i.u)^2 - 1.5 u^2)."""
    cu = np.einsum('ij,j...->i...', lattice.c, u)  # c_i . u at every node (any D)
    usq = np.sum(u * u, axis=0)  # |u|^2 at every node
    wb = lattice.w.reshape(-1, *([1] * (u.ndim - 1)))  # weights broadcast over the spatial axes
    return wb * rho * (1.0 + 3.0 * cu + 4.5 * cu ** 2 - 1.5 * usq)


def collision_operator_BGK(f, tau, force=None, lattice=D2Q9):
    """BGK collision f <- f - (f - f_eq)/tau, with optional force via shifted u_eq = u + tau*F/rho."""
    rho, u = macroscopic_observables(f, lattice)  # moments of the current state
    if force is not None:
        u = u + tau * np.asarray(force, dtype=float) / rho  # shifted equilibrium velocity
    return f - (f - equilibrium(rho, u, lattice)) / tau  # relax toward equilibrium


def streaming_operator(f, lattice=D2Q9):
    """Stream each population along c_i with np.roll (periodic wrap-around)."""
    out = np.empty_like(f)  # post-streaming state
    axes = tuple(range(f.ndim - 1))  # spatial axes of one population slice
    for i in range(len(lattice.c)):  # every population of this lattice
        out[i] = np.roll(f[i], shift=tuple(lattice.c[i])[::-1], axis=axes)  # one node along c_i (components reversed: axis 0 is the last c column)
    return out


def macroscopic_observables(f, lattice=D2Q9):
    """Macroscopic density and velocity: rho = sum f_i, u = sum f_i c_i / rho (u = 0 where rho = 0)."""
    rho = np.sum(f, axis=0)  # zeroth moment
    cb = lattice.c.reshape(lattice.c.shape[0], lattice.c.shape[1], *([1] * (f.ndim - 1)))  # (Q, D, 1, ..., 1)
    u = np.sum(f[:, None] * cb, axis=0) / np.where(rho > 0.0, rho, 1.0)  # first moment / rho
    return rho, u
