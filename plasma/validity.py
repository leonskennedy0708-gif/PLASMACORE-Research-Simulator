def assess_fluid_validity(plasma_state, reactor_state, grid_spacing_m):
    # Screening metrics only; not a proof of model validity.
    from core.constants import E_CHARGE, EPSILON_0, BOLTZMANN, ELECTRON_MASS_KG
    import numpy as np
    Te_J = plasma_state.electron_temperature_eV*E_CHARGE
    lam_D = np.sqrt(EPSILON_0*Te_J/(max(plasma_state.electron_density_m3,1.0)*E_CHARGE**2))
    return {"debye_length_m":float(lam_D),
            "grid_to_debye_ratio":float(grid_spacing_m/lam_D),
            "mean_free_path_m_estimate":float(1/max(plasma_state.neutral_density_m3*1e-20,1e-30)),
            "warning":"Screening estimates only; verify collisionality, sheath resolution and transport assumptions."}
