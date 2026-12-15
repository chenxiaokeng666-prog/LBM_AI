"""Lattice definitions: one immutable bundle per discrete velocity set (dx = dt = 1)."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)  # frozen: a lattice is fixed; eq=False: identity compare (ndarray fields)
class Lattice:
    """One quadrature: discrete velocities, weights, and opposite-direction indices."""
    c: np.ndarray      # (Q, D) discrete velocities, one row per population
    w: np.ndarray      # (Q,) quadrature weights, sum(w) = 1
    opp: np.ndarray    # (Q,) index of the opposite direction of each population


D2Q9 = Lattice(
    c=np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                [1, 1], [-1, 1], [-1, -1], [1, -1]]),  # rest, cardinals, diagonals
    w=np.array([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4),  # c_s^2 = 1/3
    opp=np.array([0, 3, 4, 1, 2, 7, 8, 5, 6]),  # opposite direction of each population
)
