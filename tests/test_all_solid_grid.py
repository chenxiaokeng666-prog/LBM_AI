"""Regression tests for all-solid (empty fluid) grid validation."""
import numpy as np
import pytest

from lbm_ai.boundaries import BCs_no_slip
from lbm_ai.simulation import Simulation


def test_step_raises_on_all_solid_grid():
    sim = Simulation(nx=4, ny=4, tau=0.8)
    sim.boundaries = [(np.ones((4, 4), dtype=bool), BCs_no_slip)]
    with pytest.raises(ValueError, match="all nodes are solid"):
        sim.step()


def test_flow_observables_raises_on_all_solid_grid():
    sim = Simulation(nx=4, ny=4, tau=0.8)
    sim.boundaries = [(np.ones((4, 4), dtype=bool), BCs_no_slip)]
    with pytest.raises(ValueError, match="all nodes are solid"):
        sim.flow_observables()
