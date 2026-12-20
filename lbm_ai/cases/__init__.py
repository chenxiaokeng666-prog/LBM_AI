from . import turbulence, experiment
from .reference_cases import cylinder, kelvin_helmholtz, poiseuille, taylor_green

CASES = {"cylinder": cylinder, "poiseuille": poiseuille, "kelvin_helmholtz": kelvin_helmholtz, "taylor_green": taylor_green, "turbulence": turbulence, "experiment": experiment}
