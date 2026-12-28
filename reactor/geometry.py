from dataclasses import dataclass

@dataclass
class ReactorGeometry:
    diameter_m: float = 0.36
    height_m: float = 0.30
    electrode_radius_m: float = 0.07
    electrode_gap_m: float = 0.06
    wall_thickness_m: float = 0.008

    def __post_init__(self):
        if min(self.diameter_m, self.height_m, self.electrode_radius_m, self.electrode_gap_m, self.wall_thickness_m) <= 0:
            raise ValueError("Geometry dimensions must be positive.")
        if self.electrode_radius_m >= self.diameter_m/2:
            raise ValueError("Electrode must fit inside chamber.")

    @property
    def volume_m3(self):
        return 3.141592653589793*(self.diameter_m/2)**2*self.height_m

    @property
    def electrode_area_m2(self):
        return 3.141592653589793*self.electrode_radius_m**2
