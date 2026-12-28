
from dataclasses import dataclass
import numpy as np


@dataclass
class PlanarResonator:
    centre_frequency_Hz: float = 2e9
    unloaded_Q: float = 100.0
    external_Q: float = 200.0
    filling_factor: float = 0.01
    ceramic: str = "alumina"
    temperature_C: float = 25.0

    def __post_init__(self):
        if (
            self.centre_frequency_Hz <= 0
            or self.unloaded_Q <= 0
            or self.external_Q <= 0
        ):
            raise ValueError("Resonator frequencies and Q values must be positive.")

        if not 0 <= self.filling_factor <= 1:
            raise ValueError("Filling factor must be between zero and one.")

        if self.ceramic.lower() not in ("alumina", "aln"):
            raise ValueError("ceramic must be 'alumina' or 'aln'.")

    @property
    def temperature_adjusted_frequency_Hz(self):
        tc = -60e-6 if self.ceramic.lower() == "alumina" else -30e-6
        return self.centre_frequency_Hz * (
            1 + tc * (self.temperature_C - 25)
        )

    def plasma_frequency_shift_Hz(self, epsilon):
        delta = complex(epsilon) - 1.0
        return (
            -0.5
            * self.filling_factor
            * self.temperature_adjusted_frequency_Hz
            * delta.real
        )

    def effective_resonance_Hz(self, epsilon):
        return max(
            1.0,
            self.temperature_adjusted_frequency_Hz
            + self.plasma_frequency_shift_Hz(epsilon)
        )

    def effective_quality_factor(self, epsilon, film_inverse_q=0.0):
        plasma_loss = self.filling_factor * max(
            0.0, complex(epsilon).imag
        )

        inverse_q = (
            1 / self.unloaded_Q
            + 1 / self.external_Q
            + plasma_loss
            + max(0.0, film_inverse_q)
        )

        return 1 / inverse_q
