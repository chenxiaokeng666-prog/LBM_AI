from . import cylinder, cylinder_wake, poiseuille, poiseuille_outflow, poiseuille_pressure, poiseuille_velocity, kelvin_helmholtz, taylor_green, turbulence, experiment

CASES = {"cylinder": cylinder, "cylinder_wake": cylinder_wake, "poiseuille": poiseuille, "poiseuille_outflow": poiseuille_outflow, "poiseuille_pressure": poiseuille_pressure, "poiseuille_velocity": poiseuille_velocity, "kelvin_helmholtz": kelvin_helmholtz, "taylor_green": taylor_green, "turbulence": turbulence, "experiment": experiment}
