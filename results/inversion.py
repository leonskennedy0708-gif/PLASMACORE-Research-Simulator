
import numpy as np
from scipy.optimize import minimize_scalar

from sensor_chip.plasma_loading import (
    drude_permittivity,
)


class DensityInverter:
    def __init__(
        self,
        resonator,
        density_min_m3=1e14,
        density_max_m3=1e19,
    ):
        if density_min_m3 <= 0 or density_max_m3 <= density_min_m3:
            raise ValueError("Invalid electron-density search range.")

        self.resonator = resonator
        self.lo = float(density_min_m3)
        self.hi = float(density_max_m3)

    def forward_frequency(
        self,
        density,
        collision_Hz,
        sheath_factor=1.0,
        film_resonance_fractional_shift=0.0,
    ):
        """Reproduce the sensor's resonance calculation."""

        f0 = self.resonator.temperature_adjusted_frequency_Hz

        eps = drude_permittivity(
            density,
            2 * np.pi * f0,
            collision_Hz,
        )

        # Match the sheath loading used by MicrowaveSensor.
        eps_effective = 1.0 + (eps - 1.0) * sheath_factor

        # Match the resonator response.
        resonance = self.resonator.effective_resonance_Hz(
            eps_effective
        )

        # Match the tungsten-film frequency shift.
        resonance *= 1.0 + film_resonance_fractional_shift

        return float(resonance)

    def invert(
        self,
        measured_frequency_Hz,
        collision_frequency_Hz,
        frequency_uncertainty_Hz,
        gas_composition,
        sheath_factor=1.0,
        film_resonance_fractional_shift=0.0,
    ):
        if not gas_composition:
            raise ValueError(
                "Gas composition must be supplied explicitly."
            )

        if frequency_uncertainty_Hz <= 0:
            raise ValueError(
                "Frequency uncertainty must be positive."
            )

        if collision_frequency_Hz < 0:
            raise ValueError(
                "Collision frequency cannot be negative."
            )

        if not 0.0 <= sheath_factor <= 1.0:
            raise ValueError(
                "Sheath factor must be between zero and one."
            )

        if film_resonance_fractional_shift <= -1.0:
            raise ValueError("Invalid film resonance shift.")

        if not np.isfinite(measured_frequency_Hz):
            raise ValueError("Measured frequency must be finite.")

        def objective(log_density):
            density = 10.0 ** log_density

            predicted_frequency = self.forward_frequency(
                density,
                collision_frequency_Hz,
                sheath_factor,
                film_resonance_fractional_shift,
            )

            residual = (
                predicted_frequency - measured_frequency_Hz
            ) / frequency_uncertainty_Hz

            return residual ** 2

        opt = minimize_scalar(
            objective,
            bounds=(
                np.log10(self.lo),
                np.log10(self.hi),
            ),
            method="bounded",
            options={"xatol": 1e-10},
        )

        density = 10.0 ** opt.x

        return {
            "electron_density_m3": float(density),
            "objective": float(opt.fun),
            "success": bool(opt.success),
            "gas_composition": dict(gas_composition),
            "collision_frequency_Hz": float(
                collision_frequency_Hz
            ),
            "sheath_factor": float(sheath_factor),
            "film_resonance_fractional_shift": float(
                film_resonance_fractional_shift
            ),
            "measured_frequency_Hz": float(
                measured_frequency_Hz
            ),
            "uncertainty_note": (
                "Conditional one-parameter fit using the sensor's "
                "forward model. Assumes collision frequency, sheath "
                "factor and film shift are known; excludes their "
                "uncertainties."
            ),
        }
