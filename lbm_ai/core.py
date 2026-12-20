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
    """Stream each population one node along c_i within the domain (plain in-domain shift,
    no wrap-around). The output is zero-initialized, so every position whose source lies
    outside the domain holds 0 until a boundary hook fills it (e.g. BCs_periodic)."""
    out = np.zeros_like(f)  # zero-initialized: from-outside positions stay 0 until a hook fills them
    ny, nx = f.shape[1], f.shape[2]  # spatial shape of one population slice
    for i in range(len(lattice.c)):  # every population of this lattice
        dy, dx = int(lattice.c[i, 1]), int(lattice.c[i, 0])  # (row, column) displacement of population i
        dst_y = slice(max(0, dy), min(ny, ny + dy))  # destination rows whose source row is in-domain
        dst_x = slice(max(0, dx), min(nx, nx + dx))  # destination columns whose source column is in-domain
        src_y = slice(dst_y.start - dy, dst_y.stop - dy)  # source rows = destination rows - dy
        src_x = slice(dst_x.start - dx, dst_x.stop - dx)  # source columns = destination columns - dx
        out[i, dst_y, dst_x] = f[i, src_y, src_x]  # copy the in-domain overlap; the rest stays 0
    return out  # post-streaming state


def macroscopic_observables(f, lattice=D2Q9):
    """Macroscopic density and velocity: rho = sum f_i, u = sum f_i c_i / rho (u = 0 where rho = 0)."""
    rho = np.sum(f, axis=0)  # zeroth moment
    cb = lattice.c.reshape(lattice.c.shape[0], lattice.c.shape[1], *([1] * (f.ndim - 1)))  # (Q, D, 1, ..., 1)
    momentum = np.sum(f[:, None] * cb, axis=0)  # first moment
    u = np.divide(momentum, rho, out=np.zeros_like(momentum, dtype=float), where=rho > 0.0)
    return rho, u
