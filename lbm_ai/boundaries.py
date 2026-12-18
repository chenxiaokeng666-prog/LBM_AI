"""Boundary conditions applied after streaming, on the fluid nodes adjacent to
the boolean solid masks (shape (ny, nx)): each scheme reconstructs the
populations that streamed in from inside the solid."""
import numpy as np

from .core import c, opp


def BCs_check_mask(f, mask):
    """Return mask as a boolean array, requiring it to match the spatial shape of f."""
    mask = np.asarray(mask, dtype=bool)                     # accept any array-like, cast to bool
    if mask.shape != f.shape[1:]:                           # mask must cover the same (ny, nx) grid as f
        raise ValueError(f"mask shape {mask.shape} does not match f spatial shape {f.shape[1:]}")  # reject mismatch
    return mask                                             # validated boolean mask


def BCs_no_slip(f, f_post, mask):
    """Half-way bounce-back: a population leaving a fluid node toward the wall
    returns to the same node with opposite direction one step later, so the
    effective wall plane sits half a lattice spacing outside the solid mask."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = f.copy()                                            # start from the streamed state, overwrite in place
    for i in range(1, 9):                                   # all eight moving directions (rest is untouched)
        nb = np.roll(mask, shift=(-c[i, 1], -c[i, 0]), axis=(0, 1))  # True where the node x + c_i is solid
        target = nb & ~mask                                 # fluid nodes facing a wall in direction i
        g[opp[i], target] = f_post[i, target]               # population sent toward the wall comes back opposite
    return g                                                # post-boundary state


def BCs_free_slip(f, f_post, mask):
    """Half-way specular reflection on fluid nodes next to an axis-aligned wall:
    the normal velocity component reverses, the tangential component is preserved."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = f.copy()                                            # start from the streamed state, overwrite in place
    if np.all(mask == mask[:, :1]):                         # mask constant along x -> y-normal (top/bottom) walls
        below = np.roll(mask, 1, axis=0) & ~mask            # fluid nodes with a solid node at y - 1
        above = np.roll(mask, -1, axis=0) & ~mask           # fluid nodes with a solid node at y + 1
        g[2, below] = f_post[4, below]                      # (0,-1) <- (0,+1) sent down: same node, normal reverses
        g[5, below] = np.roll(f_post[8], 1, axis=1)[below]  # (1,-1) <- (1,+1) from x - 1: tangential drift preserved
        g[6, below] = np.roll(f_post[7], -1, axis=1)[below] # (-1,-1) <- (-1,+1) from x + 1: tangential drift preserved
        g[4, above] = f_post[2, above]                       # (0,+1) <- (0,-1) sent up: same node, normal reverses
        g[7, above] = np.roll(f_post[6], -1, axis=1)[above]  # (-1,+1) <- (-1,-1) from x + 1: tangential drift preserved
        g[8, above] = np.roll(f_post[5], 1, axis=1)[above]  # (1,+1) <- (1,-1) from x - 1: tangential drift preserved
    elif np.all(mask == mask[:1, :]):                        # mask constant along y -> x-normal (left/right) walls
        left = np.roll(mask, 1, axis=1) & ~mask              # fluid nodes with a solid node at x - 1
        right = np.roll(mask, -1, axis=1) & ~mask            # fluid nodes with a solid node at x + 1
        g[1, left] = f_post[3, left]                         # (1,0) <- (-1,0) sent toward a left wall: same node
        g[5, left] = np.roll(f_post[6], 1, axis=0)[left]     # (1,+1) <- (-1,+1) from y - 1: tangential drift preserved
        g[8, left] = np.roll(f_post[7], -1, axis=0)[left]    # (1,-1) <- (-1,-1) from y + 1: tangential drift preserved
        g[3, right] = f_post[1, right]                       # (-1,0) <- (1,0) sent toward a right wall: same node
        g[6, right] = np.roll(f_post[5], 1, axis=0)[right]   # (-1,+1) <- (1,+1) from y - 1: tangential drift preserved
        g[7, right] = np.roll(f_post[8], -1, axis=0)[right]  # (-1,-1) <- (1,-1) from y + 1: tangential drift preserved
    else:
        raise ValueError("free-slip mask must be constant along x or y (axis-aligned wall)")  # reject generic masks
    return g                                                 # post-boundary state


def _zou_he_edge(f, mask):
    """Validate a Zou-He mask and locate the boundary column: the mask must be a
    one-node-thick solid strip, constant along y, flush with exactly one x-edge.
    Returns (left, col): left is True for a strip in column 0 (BC acts on column 1),
    False for a strip in column nx-1 (BC acts on column nx-2)."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    if not np.all(mask == mask[:1, :]):                     # mask must be constant along y (x-normal boundary)
        raise ValueError("Zou-He mask must be constant along y (x-normal boundary only)")  # reject y-varying masks
    left = bool(mask[:, 0].all())                            # True if the whole left edge column is solid
    right = bool(mask[:, -1].all())                          # True if the whole right edge column is solid
    if left == right:                                        # both or neither edge solid
        raise ValueError("Zou-He mask must touch exactly one x-edge (column 0 or column nx-1)")  # reject ambiguous masks
    if left and mask[:, 1:].any():                          # left strip must be one node thick
        raise ValueError("Zou-He mask must be one node thick (only column 0 solid)")  # reject thick left strips
    if right and mask[:, :-1].any():                         # right strip must be one node thick
        raise ValueError("Zou-He mask must be one node thick (only column nx-1 solid)")  # reject thick right strips
    col = 1 if left else mask.shape[1] - 2                   # fluid column adjacent to the solid strip
    return left, col                                         # which side, and where the BC acts


def BCs_velocity_zou_he(u):
    """Zou-He velocity boundary (open-channel inlet/outlet) as a factory: u = (u_x, u_y),
    each a scalar or a 1D array of length ny (a 1D u_x enables a parabolic inlet).
    Returns a closure with the standard signature bc(f, f_post, mask) -> g. The mask is
    a one-node-thick solid strip flush with the left or right domain edge; the scheme
    acts on the adjacent fluid column and reconstructs the populations that streamed
    in from the solid (directions 1, 5, 8 on the left; 3, 6, 7 on the right).
    x-normal boundaries only (channel in x); y-normal support is a possible extension.
    Where the boundary column meets a top/bottom wall mask the two BCs target the same
    node: list wall entries before the Zou-He entries in Simulation.boundaries so the
    corners inherit the Zou-He reconstruction. Zou-He loses stability at small tau."""
    def bc(f, f_post, mask):
        left, col = _zou_he_edge(f, mask)                   # validate mask, locate the boundary column
        ny = mask.shape[0]                                  # number of rows the profile spans
        ux = np.broadcast_to(np.asarray(u[0], dtype=float), (ny,))  # prescribed u_x per row (scalar or length ny)
        uy = np.broadcast_to(np.asarray(u[1], dtype=float), (ny,))  # prescribed u_y per row (scalar or length ny)
        g = f.copy()                                         # start from the streamed state, overwrite in place
        f0, f1, f2, f3, f4, f5, f6, f7, f8 = (f[i, :, col] for i in range(9))  # known populations at the boundary column
        if left:                                             # solid at x-1: unknown incoming populations are 1, 5, 8
            rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - ux)  # mass identity with prescribed u_x
            g[1, :, col] = f3 + (2.0 / 3.0) * rho * ux       # Zou-He closure: non-equilibrium bounce-back of f1 vs f3
            s = rho - (f0 + f2 + f3 + f4 + f6 + f7) - g[1, :, col]  # f5 + f8 from the mass identity
            d = rho * uy - (f2 - f4) - (f6 - f7)              # f5 - f8 from the y-momentum identity
            g[5, :, col] = 0.5 * (s + d)                     # diagonal with c_y = +1
            g[8, :, col] = 0.5 * (s - d)                     # diagonal with c_y = -1
        else:                                                # solid at x+1: unknown incoming populations are 3, 6, 7
            rho = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / (1.0 + ux)  # mass identity with prescribed u_x
            g[3, :, col] = f1 - (2.0 / 3.0) * rho * ux       # Zou-He closure: non-equilibrium bounce-back of f3 vs f1
            s = rho - (f0 + f1 + f2 + f4 + f5 + f8) - g[3, :, col]  # f6 + f7 from the mass identity
            d = rho * uy - (f2 - f4) - (f5 - f8)              # f6 - f7 from the y-momentum identity
            g[6, :, col] = 0.5 * (s + d)                     # diagonal with c_y = +1
            g[7, :, col] = 0.5 * (s - d)                     # diagonal with c_y = -1
        return g                                             # post-boundary state
    return bc                                                # closure capturing the prescribed velocity


def BCs_pressure_zou_he(rho):
    """Zou-He pressure boundary (open-channel inlet/outlet) as a factory: rho is a
    scalar or a 1D array of length ny. Returns a closure with the standard signature
    bc(f, f_post, mask) -> g. Mask convention and corner handling are identical to
    BCs_velocity_zou_he; the density is prescribed and u_x follows from the mass
    identity, with the diagonal closures f5 = f6 + rho*u_x/6, f8 = f7 + rho*u_x/6
    (left) and f6 = f5 - rho*u_x/6, f7 = f8 - rho*u_x/6 (right). x-normal only;
    Zou-He loses stability at small tau."""
    def bc(f, f_post, mask):
        left, col = _zou_he_edge(f, mask)                   # validate mask, locate the boundary column
        ny = mask.shape[0]                                  # number of rows the profile spans
        r = np.broadcast_to(np.asarray(rho, dtype=float), (ny,))  # prescribed rho per row (scalar or length ny)
        g = f.copy()                                         # start from the streamed state, overwrite in place
        f0, f1, f2, f3, f4, f5, f6, f7, f8 = (f[i, :, col] for i in range(9))  # known populations at the boundary column
        if left:                                             # solid at x-1: unknown incoming populations are 1, 5, 8
            ux = 1.0 - (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / r  # u_x from the mass identity with prescribed rho
            g[1, :, col] = f3 + (2.0 / 3.0) * r * ux          # Zou-He closure: non-equilibrium bounce-back of f1 vs f3
            g[5, :, col] = f6 + r * ux / 6.0                 # diagonal closure with c_y = +1
            g[8, :, col] = f7 + r * ux / 6.0                 # diagonal closure with c_y = -1
        else:                                                # solid at x+1: unknown incoming populations are 3, 6, 7
            ux = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / r - 1.0  # u_x from the mass identity with prescribed rho
            g[3, :, col] = f1 - (2.0 / 3.0) * r * ux          # Zou-He closure: non-equilibrium bounce-back of f3 vs f1
            g[6, :, col] = f5 - r * ux / 6.0                 # diagonal closure with c_y = +1
            g[7, :, col] = f8 - r * ux / 6.0                 # diagonal closure with c_y = -1
        return g                                             # post-boundary state
    return bc                                                # closure capturing the prescribed density
