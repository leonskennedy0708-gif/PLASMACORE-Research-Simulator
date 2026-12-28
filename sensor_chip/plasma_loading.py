import numpy as np
from core.constants import E_CHARGE, ELECTRON_MASS_KG, EPSILON_0

def drude_permittivity(electron_density_m3, angular_frequency_rad_s, collision_frequency_Hz):
    if electron_density_m3 < 0 or angular_frequency_rad_s <= 0 or collision_frequency_Hz < 0:
        raise ValueError("Invalid Drude model input.")
    omega_pe2 = electron_density_m3*E_CHARGE**2/(EPSILON_0*ELECTRON_MASS_KG)
    nu = 2*np.pi*collision_frequency_Hz
    omega = angular_frequency_rad_s
    return 1.0 - omega_pe2/(omega*(omega+1j*nu))

def estimate_sheath_thickness(electron_density_m3, electron_temperature_eV, sheath_voltage_V=0):
    Te_J = electron_temperature_eV*E_CHARGE
    lam = np.sqrt(EPSILON_0*Te_J/(max(electron_density_m3,1.0)*E_CHARGE**2))
    return float(lam*np.sqrt(1+max(sheath_voltage_V,0)/max(electron_temperature_eV,1e-9)))

def sheath_sensing_factor(sheath_m, penetration_m=0.01):
    return float(np.exp(-max(sheath_m,0)/penetration_m))
