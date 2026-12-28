from dataclasses import dataclass

@dataclass
class TungstenFilm:
    thickness_m: float = 0.0
    conductivity_S_m: float = 1.8e7
    maximum_allowed_thickness_m: float = 2e-6
    protective_factor: float = 1.0

    def __post_init__(self):
        if self.thickness_m < 0 or self.conductivity_S_m <= 0 or self.maximum_allowed_thickness_m <= 0:
            raise ValueError("Invalid tungsten film parameters.")
        if not 0 <= self.protective_factor <= 1:
            raise ValueError("protective_factor must be in [0,1].")

    @property
    def fouling_fraction(self):
        return min(1.0, self.thickness_m*self.protective_factor/self.maximum_allowed_thickness_m)

    def inverse_quality_factor(self):
        # Effective illustrative loss coefficient; requires calibration.
        return 0.15*self.fouling_fraction

    def resonance_fractional_shift(self):
        return -0.002*self.fouling_fraction
