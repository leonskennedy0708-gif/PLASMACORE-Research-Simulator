import numpy as np
from core.data_models import PlasmaField

class AxisymmetricFluidModel:
    """Illustrative normalized r-z profile, not a self-consistent fluid solver."""
    def __init__(self, radial_cells=61, axial_cells=51, electrode_radius_m=0.07, electrode_gap_m=0.06):
        if radial_cells < 5 or axial_cells < 5:
            raise ValueError("Use at least five cells in each direction.")
        self.radial_cells, self.axial_cells = radial_cells, axial_cells
        self.electrode_radius_m, self.electrode_gap_m = electrode_radius_m, electrode_gap_m
        self.dr = electrode_radius_m/(radial_cells-1)
        self.dz = electrode_gap_m/(axial_cells-1)

    def solve(self, plasma_state):
        r = np.linspace(0, self.electrode_radius_m, self.radial_cells)
        z = np.linspace(0, self.electrode_gap_m, self.axial_cells)
        R, Z = np.meshgrid(r, z, indexing="ij")
        radial = np.exp(-0.25*(R/max(self.electrode_radius_m,1e-12))**2)
        axial = 0.85 + 0.15*np.cos(np.pi*Z/self.electrode_gap_m)
        profile = radial*axial
        profile /= np.mean(profile)
        ne = plasma_state.electron_density_m3*profile
        te = plasma_state.electron_temperature_eV*(0.95+0.05*np.cos(np.pi*Z/self.electrode_gap_m))
        return PlasmaField(r, z, ne, te)
