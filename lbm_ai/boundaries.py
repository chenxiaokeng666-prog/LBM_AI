"""Boundary conditions applied after streaming, on the fluid nodes adjacent to
the boolean solid masks (shape (ny, nx)): each scheme reconstructs the
populations that streamed in from inside the solid. Hook contract:
bc(f, f_post, mask, solid) -> g, with mask the hook's own mask and solid the
union of all boundary masks; hooks write only to nodes that are fluid in that
union. Direct calls may omit solid, which then defaults to the hook's own mask.
BCs_periodic is the exception: it refills every from-outside slot (fluid and solid)
so plain-shift streaming plus the periodic hook is bitwise identical to wrapped
np.roll streaming, keeping total mass conserved."""
import numpy as np

from .core import c, opp


def BCs_check_mask(f, mask):
    """Return mask as a boolean array, requiring it to match the spatial shape of f."""
    mask = np.asarray(mask, dtype=bool)                     # accept any array-like, cast to bool
    if mask.shape != f.shape[1:]:                           # mask must cover the same (ny, nx) grid as f
        raise ValueError(f"mask shape {mask.shape} does not match f spatial shape {f.shape[1:]}")  # reject mismatch
    return mask                                             # validated boolean mask


def _shift(mask, dy, dx):
    """Non-periodic neighbour lookup: out[y, x] = mask[y - dy, x - dx], with False wherever
    the source index falls outside the domain. This is np.roll without the wrap-around."""
    out = np.zeros_like(mask)                               # False everywhere: out-of-domain sources default to False
    ny, nx = mask.shape                                     # spatial shape of the mask
    y_dst = slice(max(0, dy), min(ny, ny + dy))             # destination rows whose source row y - dy exists
    x_dst = slice(max(0, dx), min(nx, nx + dx))             # destination columns whose source column x - dx exists
    y_src = slice(y_dst.start - dy, y_dst.stop - dy)        # source rows = destination rows - dy
    x_src = slice(x_dst.start - dx, x_dst.stop - dx)        # source columns = destination columns - dx
    out[y_dst, x_dst] = mask[y_src, x_src]                  # copy the valid overlap; the rest stays False
    return out                                              # boolean (ny, nx) shifted mask without wrap-around


def BCs_no_slip(f, f_post, mask, solid=None):
    """Half-way bounce-back: a population leaving a fluid node toward the wall
    returns to the same node with opposite direction one step later, so the
    effective wall plane sits half a lattice spacing outside the solid mask."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    if solid is None:                                       # direct call without the union: fall back to the own mask
        solid = mask                                        # the union of a single mask is the mask itself
    g = f.copy()                                            # start from the streamed state, overwrite in place
    for i in range(1, 9):                                   # all eight moving directions (rest is untouched)
        nb = _shift(mask, -c[i, 1], -c[i, 0])               # True where the node x + c_i is solid (no wrap-around)
        target = nb & ~solid                                # union-fluid nodes facing a wall in direction i
        g[opp[i], target] = f_post[i, target]               # population sent toward the wall comes back opposite
    return g                                                # post-boundary state


def BCs_no_slip_exact_mass(f, f_post, mask, solid=None):
    """Half-way bounce-back with exact global-mass bookkeeping: the fluid update is
    identical to BCs_no_slip, and the hook's net mass change is subtracted from the
    solid nodes' rest populations. This keeps the *global* mass sum exact, but it is
    bookkeeping — the compensating amount is parked in solid rest populations that
    the fluid never reads (rest populations do not stream, solid nodes are not
    collided, and hooks only write fluid nodes) — not a direct conservation of the
    fluid mass itself."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    g = BCs_no_slip(f, f_post, mask, solid)                 # the usual half-way bounce-back on the fluid nodes
    delta = float(g.sum() - f.sum())                        # net mass the hook injected into the fluid
    n = int(mask.sum())                                     # number of solid nodes in the mask
    if n:                                                   # guard: an empty mask injects nothing
        g[0, mask] -= delta / n                            # park the opposite amount in the solid rest populations
    return g                                                # post-boundary state, global mass unchanged


def BCs_free_slip(f, f_post, mask, solid=None):
    """Half-way specular reflection on fluid nodes next to an axis-aligned wall:
    the normal velocity component reverses, the tangential component is preserved."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    if solid is None:                                       # direct call without the union: fall back to the own mask
        solid = mask                                        # the union of a single mask is the mask itself
    g = f.copy()                                            # start from the streamed state, overwrite in place
    if np.all(mask == mask[:, :1]):                         # mask constant along x -> y-normal (top/bottom) walls
        below = _shift(mask, 1, 0) & ~solid                 # union-fluid nodes with a solid node at y - 1
        above = _shift(mask, -1, 0) & ~solid                # union-fluid nodes with a solid node at y + 1
        g[2, below] = f_post[4, below]                      # (0,-1) <- (0,+1) sent down: same node, normal reverses
        g[5, below] = np.roll(f_post[8], 1, axis=1)[below]  # (1,-1) <- (1,+1) from x - 1: tangential drift preserved
        g[6, below] = np.roll(f_post[7], -1, axis=1)[below] # (-1,-1) <- (-1,+1) from x + 1: tangential drift preserved
        g[4, above] = f_post[2, above]                       # (0,+1) <- (0,-1) sent up: same node, normal reverses
        g[7, above] = np.roll(f_post[6], -1, axis=1)[above]  # (-1,+1) <- (-1,-1) from x + 1: tangential drift preserved
        g[8, above] = np.roll(f_post[5], 1, axis=1)[above]  # (1,+1) <- (1,-1) from x - 1: tangential drift preserved
    elif np.all(mask == mask[:1, :]):                        # mask constant along y -> x-normal (left/right) walls
        left = _shift(mask, 0, 1) & ~solid                  # union-fluid nodes with a solid node at x - 1
        right = _shift(mask, 0, -1) & ~solid                # union-fluid nodes with a solid node at x + 1
        g[1, left] = f_post[3, left]                         # (1,0) <- (-1,0) sent toward a left wall: same node
        g[5, left] = np.roll(f_post[6], 1, axis=0)[left]     # (1,+1) <- (-1,+1) from y - 1: tangential drift preserved
        g[8, left] = np.roll(f_post[7], -1, axis=0)[left]    # (1,-1) <- (-1,-1) from y + 1: tangential drift preserved
        g[3, right] = f_post[1, right]                       # (-1,0) <- (1,0) sent toward a right wall: same node
        g[6, right] = np.roll(f_post[5], 1, axis=0)[right]   # (-1,+1) <- (1,+1) from y - 1: tangential drift preserved
        g[7, right] = np.roll(f_post[8], -1, axis=0)[right]  # (-1,-1) <- (1,-1) from y + 1: tangential drift preserved
    else:
        raise ValueError("free-slip mask must be constant along x or y (axis-aligned wall)")  # reject generic masks
    return g                                                 # post-boundary state


def BCs_periodic(f, f_post, mask, solid=None):
    """Explicit periodic boundary hook: refills the populations that plain-shift streaming
    could not deliver because their source lies outside the domain. The mask must be
    all-False (this hook owns no solids); it is registered as
    (np.zeros((ny, nx), dtype=bool), BCs_periodic). For each moving direction, every node
    whose streaming source (y - c_iy, x - c_ix) lies outside the domain (corners included)
    receives the value the old wrapped streaming would have delivered: the fully wrapped
    f_post (np.roll reads are fine here; the wrap danger was in writes and mask lookups).
    Refills cover fluid and solid nodes alike: plain shift drops populations leaving the
    domain, and refilling solid from-outside slots too is what keeps total mass conserved
    and the whole state bitwise identical to wrapped streaming. This amends the union-solid
    write contract for this hook only; every other scheme still writes only to union-fluid
    nodes. One hook serves both fully periodic domains and 'periodic in x, walls in y'
    domains with no configuration."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    if mask.any():                                          # this hook owns no solids
        raise ValueError("BCs_periodic mask must be all-False (it owns no solids)")  # reject solid-owning masks
    g = f.copy()                                            # start from the streamed state, overwrite in place
    ny, nx = mask.shape                                     # spatial shape of the domain
    for i in range(1, len(c)):                              # moving directions only (rest does not stream)
        dy, dx = int(c[i, 1]), int(c[i, 0])                 # (row, column) displacement of population i
        rows_out = np.zeros(ny, dtype=bool)                 # destination rows whose source row is outside
        if dy > 0:                                          # source row y - dy < 0 for the leading rows
            rows_out[:dy] = True                            # mark the leading rows
        elif dy < 0:                                        # source row y - dy >= ny for the trailing rows
            rows_out[dy:] = True                            # mark the trailing rows
        cols_out = np.zeros(nx, dtype=bool)                 # destination columns whose source column is outside
        if dx > 0:                                          # source column x - dx < 0 for the leading columns
            cols_out[:dx] = True                            # mark the leading columns
        elif dx < 0:                                        # source column x - dx >= nx for the trailing columns
            cols_out[dx:] = True                            # mark the trailing columns
        target = rows_out[:, None] | cols_out[None, :]      # from-outside nodes (one or both axes, corners included)
        if target.any():                                    # guard: nothing to refill when no source is outside
            wrapped = np.roll(f_post[i], shift=(dy, dx), axis=(0, 1))  # old wrapped delivery for this direction
            g[i, target] = wrapped[target]                  # refill every from-outside slot with the wrapped value
    return g                                                # post-boundary state


def _edge_strip(f, mask, what):
    """Validate an x-normal edge-strip solid mask and locate its side: the mask must
    be a one-node-thick solid strip, constant along y, flush with exactly one x-edge
    (column 0 or column nx-1). Returns (left, col): left is True for a strip in
    column 0 (the BC acts on the adjacent fluid column 1), False for a strip in
    column nx-1 (BC on column nx-2). Shared by the Zou-He and outflow schemes;
    `what` names the family in the error messages."""
    mask = BCs_check_mask(f, mask)                          # validate the solid mask against f
    if not np.all(mask == mask[:1, :]):                     # mask must be constant along y (x-normal boundary)
        raise ValueError(f"{what} mask must be constant along y (x-normal boundary only)")  # reject y-varying masks
    left = bool(mask[:, 0].all())                            # True if the whole left edge column is solid
    right = bool(mask[:, -1].all())                          # True if the whole right edge column is solid
    if left == right:                                        # both or neither edge solid
        raise ValueError(f"{what} mask must touch exactly one x-edge (column 0 or column nx-1)")  # reject ambiguous masks
    if left and mask[:, 1:].any():                          # left strip must be one node thick
        raise ValueError(f"{what} mask must be one node thick (only column 0 solid)")  # reject thick left strips
    if right and mask[:, :-1].any():                         # right strip must be one node thick
        raise ValueError(f"{what} mask must be one node thick (only column nx-1 solid)")  # reject thick right strips
    return left, (1 if left else mask.shape[1] - 2)          # which side, and the adjacent fluid column the BC acts on


def BCs_velocity_zou_he(u):
    """Zou-He velocity boundary (open-channel inlet/outlet) as a factory: u = (u_x, u_y),
    each a scalar or a 1D array of length ny (a 1D u_x enables a parabolic inlet).
    Returns a closure with the standard signature bc(f, f_post, mask, solid) -> g. The mask is
    a one-node-thick solid strip flush with the left or right domain edge; the scheme
    acts on the adjacent fluid column and reconstructs the populations that streamed
    in from the solid (directions 1, 5, 8 on the left; 3, 6, 7 on the right).
    x-normal boundaries only (channel in x); y-normal support is a possible extension.
    Where the boundary column meets a top/bottom wall mask the two BCs target the same
    node: list wall entries before the Zou-He entries in Simulation.boundaries so the
    corners inherit the Zou-He reconstruction. Zou-He loses stability at small tau."""
    def bc(f, f_post, mask, solid=None):
        left, col = _edge_strip(f, mask, "Zou-He")           # validate mask, locate the boundary column
        if solid is None:                                   # direct call without the union: fall back to the own mask
            solid = mask                                    # the union of a single mask is the mask itself
        ny = mask.shape[0]                                  # number of rows the profile spans
        fluid = ~solid[:, col]                              # rows of the acting column that are fluid in the union
        ux = np.broadcast_to(np.asarray(u[0], dtype=float), (ny,))  # prescribed u_x per row (scalar or length ny)
        uy = np.broadcast_to(np.asarray(u[1], dtype=float), (ny,))  # prescribed u_y per row (scalar or length ny)
        g = f.copy()                                         # start from the streamed state, overwrite in place
        f0, f1, f2, f3, f4, f5, f6, f7, f8 = (f[i, :, col] for i in range(9))  # known populations at the boundary column
        if left:                                             # solid at x-1: unknown incoming populations are 1, 5, 8
            rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - ux)  # mass identity with prescribed u_x
            g[1, fluid, col] = (f3 + (2.0 / 3.0) * rho * ux)[fluid]  # Zou-He closure on union-fluid rows only
            s = rho - (f0 + f2 + f3 + f4 + f6 + f7) - g[1, :, col]  # f5 + f8 from the mass identity
            d = rho * uy - (f2 - f4) - (f6 - f7)              # f5 - f8 from the y-momentum identity
            g[5, fluid, col] = (0.5 * (s + d))[fluid]         # diagonal with c_y = +1, union-fluid rows only
            g[8, fluid, col] = (0.5 * (s - d))[fluid]         # diagonal with c_y = -1, union-fluid rows only
        else:                                                # solid at x+1: unknown incoming populations are 3, 6, 7
            rho = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / (1.0 + ux)  # mass identity with prescribed u_x
            g[3, fluid, col] = (f1 - (2.0 / 3.0) * rho * ux)[fluid]  # Zou-He closure on union-fluid rows only
            s = rho - (f0 + f1 + f2 + f4 + f5 + f8) - g[3, :, col]  # f6 + f7 from the mass identity
            d = rho * uy - (f2 - f4) - (f5 - f8)              # f6 - f7 from the y-momentum identity
            g[6, fluid, col] = (0.5 * (s + d))[fluid]         # diagonal with c_y = +1, union-fluid rows only
            g[7, fluid, col] = (0.5 * (s - d))[fluid]         # diagonal with c_y = -1, union-fluid rows only
        return g                                             # post-boundary state
    return bc                                                # closure capturing the prescribed velocity


def BCs_pressure_zou_he(rho):
    """Zou-He pressure boundary (open-channel inlet/outlet) as a factory: rho is a
    scalar or a 1D array of length ny. Returns a closure with the standard signature
    bc(f, f_post, mask, solid) -> g. Mask convention and corner handling are identical to
    BCs_velocity_zou_he; the density is prescribed, u_x follows from the mass
    identity, g_1 = f_3 + (2/3) rho u_x by non-equilibrium bounce-back, and the two
    diagonal unknowns close from the mass and y-momentum identities with the
    standard zero-tangential-velocity contract u_y = 0: f_5 + f_8 from mass and
    f_5 - f_8 = (f_4 - f_2) + (f_7 - f_6) at a left strip (f_6 - f_7 = (f_4 - f_2)
    + (f_8 - f_5) mirrored at a right strip). An earlier opposite-pair closure
    (f_5 = f_6 + rho*u_x/6, f_8 = f_7 + rho*u_x/6) conserved density to machine
    precision but silently injected tangential momentum, biasing the pressure-driven
    channel by several percent. x-normal only; Zou-He loses stability at small tau."""
    def bc(f, f_post, mask, solid=None):
        left, col = _edge_strip(f, mask, "Zou-He")           # validate mask, locate the boundary column
        if solid is None:                                   # direct call without the union: fall back to the own mask
            solid = mask                                    # the union of a single mask is the mask itself
        ny = mask.shape[0]                                  # number of rows the profile spans
        fluid = ~solid[:, col]                              # rows of the acting column that are fluid in the union
        r = np.broadcast_to(np.asarray(rho, dtype=float), (ny,))  # prescribed rho per row (scalar or length ny)
        g = f.copy()                                         # start from the streamed state, overwrite in place
        f0, f1, f2, f3, f4, f5, f6, f7, f8 = (f[i, :, col] for i in range(9))  # known populations at the boundary column
        if left:                                             # solid at x-1: unknown incoming populations are 1, 5, 8
            ux = 1.0 - (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / r  # u_x from the mass identity with prescribed rho
            g[1, fluid, col] = (f3 + (2.0 / 3.0) * r * ux)[fluid]  # Zou-He closure on union-fluid rows only
            s = r - (f0 + f2 + f3 + f4 + f6 + f7) - g[1, :, col]  # f5 + f8 from the mass identity
            d = - (f2 - f4) - (f6 - f7)                      # f5 - f8 from the y-momentum identity with u_y = 0
            g[5, fluid, col] = (0.5 * (s + d))[fluid]         # diagonal with c_y = +1, union-fluid rows only
            g[8, fluid, col] = (0.5 * (s - d))[fluid]         # diagonal with c_y = -1, union-fluid rows only
        else:                                                # solid at x+1: unknown incoming populations are 3, 6, 7
            ux = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / r - 1.0  # u_x from the mass identity with prescribed rho
            g[3, fluid, col] = (f1 - (2.0 / 3.0) * r * ux)[fluid]  # Zou-He closure on union-fluid rows only
            s = r - (f0 + f1 + f2 + f4 + f5 + f8) - g[3, :, col]  # f6 + f7 from the mass identity
            d = - (f2 - f4) - (f5 - f8)                      # f6 - f7 from the y-momentum identity with u_y = 0
            g[6, fluid, col] = (0.5 * (s + d))[fluid]         # diagonal with c_y = +1, union-fluid rows only
            g[7, fluid, col] = (0.5 * (s - d))[fluid]         # diagonal with c_y = -1, union-fluid rows only
        return g                                             # post-boundary state
    return bc                                                # closure capturing the prescribed density


def _outflow_unknowns(left):
    """Populations that streamed in from the solid strip at the BC column: directions
    with c_x = +1 (1, 5, 8) at a left strip, c_x = -1 (3, 6, 7) at a right strip."""
    return (1, 5, 8) if left else (3, 6, 7)                # incoming directions per side


def BCs_outflow_zero_gradient(f, f_post, mask, solid=None):
    """Zero-gradient (first-order copy-from-neighbour) open outflow: each unknown
    population at the BC column is copied from the same population at the interior
    column, so whatever leaves the interior passes through unchanged. The simplest
    open boundary, adequate when the outflow is roughly aligned with the boundary
    normal. x-normal boundaries only (same strip mask convention as the Zou-He BCs)."""
    left, bc_col = _edge_strip(f, mask, "Outflow")          # validate mask, locate the BC column
    if solid is None:                                       # direct call without the union: fall back to the own mask
        solid = mask                                        # the union of a single mask is the mask itself
    fluid = ~solid[:, bc_col]                               # rows of the BC column that are fluid in the union
    interior_col = 2 if left else f.shape[2] - 3            # interior column the outflow reads (2 or nx-3)
    g = f.copy()                                            # start from the streamed state, overwrite in place
    for i in _outflow_unknowns(left):                      # only the populations streamed in from the strip
        g[i, fluid, bc_col] = f[i, fluid, interior_col]     # zero normal gradient on union-fluid rows only
    return g                                                # post-boundary state


def BCs_outflow_convective(U_c=None):
    """Convective open outflow as a factory, returning a closure with the standard
    signature bc(f, f_post, mask, solid) -> g. The condition df/dt + U_c df/dn = 0 is
    discretized with forward Euler in time and a one-sided upwind difference in space
    (dt = dx = 1), both at the previous step:
        f_new[i, bc_col] = f_prev[i, bc_col] - U_c * (f_prev[i, bc_col] - f_prev[i, interior_col])
    applied only to the populations streamed in from the strip. Notes: (a) the
    canonical literature form applies the convective condition to the whole outlet
    column; this implementation deliberately applies it only to the populations
    streamed in from the strip, for structural consistency with the other BCs in this
    file; (b) the closure is stateful (previous-step slices kept in a one-element
    list), so re-running a Simulation reuses the stored state (acceptable for a
    playground); (c) on the first call, with no stored state, it falls back to the
    zero-gradient copy; (d) U_c is signed (positive toward +x at a right strip,
    negative at a left strip), computed adaptively as the interior-column mean u_x
    when None, and clamped to |U_c| <= 1 for explicit upwind stability; (e) x-normal
    boundaries only."""
    state = []                                              # one-element mutable container for the previous-step slices
    def bc(f, f_post, mask, solid=None):
        left, bc_col = _edge_strip(f, mask, "Outflow")      # validate mask, locate the BC column
        if solid is None:                                   # direct call without the union: fall back to the own mask
            solid = mask                                    # the union of a single mask is the mask itself
        fluid = ~solid[:, bc_col]                           # rows of the BC column that are fluid in the union
        interior_col = 2 if left else f.shape[2] - 3        # interior column the outflow reads (2 or nx-3)
        unknowns = _outflow_unknowns(left)                # populations streamed in from the strip
        g = f.copy()                                        # start from the streamed state, overwrite in place
        uc = U_c                                            # prescribed convection velocity, if given
        if uc is None:                                      # adaptive: mean u_x over the interior column
            rho_col = np.sum(f[:, :, interior_col], axis=0)  # density at the interior column from f
            ux_col = (f[1] + f[5] + f[8] - f[3] - f[6] - f[7])[:, interior_col] / rho_col  # u_x per row
            uc = float(np.mean(ux_col))                    # column-averaged u_x as the convection velocity
        uc = float(np.clip(uc, -1.0, 1.0))                  # clamp |U_c| <= 1 for explicit upwind stability
        f_bc = np.stack([f[i, :, bc_col] for i in unknowns])     # unknown populations at the BC column now
        f_int = np.stack([f[i, :, interior_col] for i in unknowns])  # same populations at the interior column now
        if not state:                                       # first call: no previous state stored
            new_bc = f_int.copy()                           # fall back to the zero-gradient copy
        else:                                               # steady calls: convective update from the previous step
            prev_bc, prev_int = state[0]                    # previous-step BC and interior slices
            new_bc = prev_bc - uc * (prev_bc - prev_int)     # forward Euler + upwind difference, dt = dx = 1
        for k, i in enumerate(unknowns):                    # overwrite only the unknown populations
            g[i, fluid, bc_col] = new_bc[k][fluid]          # reconstructed populations on union-fluid rows only
        state[:] = [(new_bc, f_int)]                        # store this step's slices as the next step's previous state
        return g                                            # post-boundary state
    return bc                                               # stateful closure capturing U_c
