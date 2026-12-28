import numpy as np
from core.constants import E_CHARGE, ELECTRON_MASS_KG, EPSILON_0, BOLTZMANN

class GlobalPlasmaModel:
    """Reduced global-model surrogate; not a validated chemistry solver."""
    def __init__(self, initial_density_m3=3e16, initial_temperature_eV=1.2):
        self.initial_density_m3 = float(initial_density_m3)
        self.initial_temperature_eV = float(initial_temperature_eV)

    def solve(self, reactor_state):
        p = reactor_state.pressure_Pa
        Tg = reactor_state.gas_temperature_K
        n_g = p/(BOLTZMANN*Tg)
        power_factor = np.sqrt(max(reactor_state.rf_power_W, 1.0)/125.0)
        pressure_factor = np.sqrt(max(p, 1e-9)/0.07)
        ne = self.initial_density_m3*power_factor/pressure_factor
        Te = self.initial_temperature_eV*(1 + 0.03*np.log(max(reactor_state.rf_power_W, 1.0)/125.0 + 1.0))
        omega_pe = np.sqrt(ne*E_CHARGE**2/(EPSILON_0*ELECTRON_MASS_KG))
        # Approximate electron-neutral collision frequency, explicitly a surrogate.
        nu = 1.0e8*(n_g/1.0e19)
        return __import__("core.data_models", fromlist=["PlasmaState"]).PlasmaState(
            electron_density_m3=float(ne), electron_temperature_eV=float(Te),
            ion_density_m3=float(ne), neutral_density_m3=float(n_g),
            plasma_frequency_Hz=float(omega_pe/(2*np.pi)),
            collision_frequency_Hz=float(nu),
            diagnostics={"model":"reduced global surrogate", "power_W":reactor_state.rf_power_W,
                         "pressure_Pa":p, "collision_model":"approximate"},
            simulated=True)
