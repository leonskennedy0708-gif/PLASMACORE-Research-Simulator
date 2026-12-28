
import numpy as np

from core.data_models import SensorMeasurement
from .plasma_loading import (
    drude_permittivity,
    estimate_sheath_thickness,
    sheath_sensing_factor,
)
from .contamination import TungstenFilm
from .resonator import PlanarResonator


class MicrowaveSensor:
    def __init__(
        self,
        resonator=None,
        frequency_min_Hz=1e8,
        frequency_max_Hz=5e9,
        points=1601,
        noise_std_db=0.02,
        random_seed=42,
        film=None,
    ):
        if (
            frequency_min_Hz <= 0
            or frequency_max_Hz <= frequency_min_Hz
            or points < 101
        ):
            raise ValueError("Invalid frequency sweep.")

        if noise_std_db < 0:
            raise ValueError("Noise standard deviation cannot be negative.")

        self.resonator = resonator or PlanarResonator()
        self.frequency_min_Hz = frequency_min_Hz
        self.frequency_max_Hz = frequency_max_Hz
        self.points = points
        self.noise_std_db = noise_std_db
        self.rng = np.random.default_rng(random_seed)
        self.film = film or TungstenFilm()

    def measure(self, plasma_state, gas_composition):
        if not gas_composition:
            raise ValueError("Gas composition must be supplied explicitly.")

        total = sum(gas_composition.values())

        if total <= 0 or any(v < 0 for v in gas_composition.values()):
            raise ValueError("Invalid gas composition.")

        composition = {
            k: v / total for k, v in gas_composition.items()
        }

        f = np.linspace(
            self.frequency_min_Hz,
            self.frequency_max_Hz,
            self.points,
        )

        f0 = self.resonator.temperature_adjusted_frequency_Hz

        eps = drude_permittivity(
            plasma_state.electron_density_m3,
            2 * np.pi * f0,
            plasma_state.collision_frequency_Hz,
        )

        sheath = estimate_sheath_thickness(
            plasma_state.electron_density_m3,
            plasma_state.electron_temperature_eV,
            plasma_state.sheath_voltage_V,
        )

        factor = sheath_sensing_factor(sheath)
        eps_eff = 1 + (eps - 1) * factor

        resonance = self.resonator.effective_resonance_Hz(eps_eff)
        resonance *= 1 + self.film.resonance_fractional_shift()

        q = self.resonator.effective_quality_factor(
            eps_eff,
            self.film.inverse_quality_factor(),
        )

        detuning = (f - resonance) / resonance
        denominator = 1 + 2j * q * detuning

        coupling = q / self.resonator.external_Q

        if not 0 <= coupling <= 1:
            raise ValueError(
                "Equivalent resonator coupling must be between zero and one."
            )

        # Ideal, noise-free two-port equivalent-resonator response.
        ideal_s21 = 1 - coupling / denominator
        ideal_s11 = -coupling / denominator

        # Check passivity on the ideal response, before adding noise.
        ideal_power_sum = (
            np.abs(ideal_s11) ** 2
            + np.abs(ideal_s21) ** 2
        )

        maximum_ideal_power = float(np.max(ideal_power_sum))
        ideal_passive = maximum_ideal_power <= 1.0 + 1e-10

        # Add measurement noise to the complex S-parameter measurements.
        # Noisy measurements are not required to satisfy strict passivity.
        noise_std_linear = self.noise_std_db / 8.686

        if noise_std_linear > 0:
            noise_s11 = noise_std_linear * (
                self.rng.normal(size=len(f))
                + 1j * self.rng.normal(size=len(f))
            )

            noise_s21 = noise_std_linear * (
                self.rng.normal(size=len(f))
                + 1j * self.rng.normal(size=len(f))
            )

            s11 = ideal_s11 + noise_s11
            s21 = ideal_s21 + noise_s21
        else:
            s11 = ideal_s11.copy()
            s21 = ideal_s21.copy()

        # Detect resonance from the ideal response to avoid noise-driven
        # shifts in the reported resonance frequency.
        idx = int(np.argmin(np.abs(ideal_s21)))
        detected = float(f[idx])

        return SensorMeasurement(
            frequency_Hz=f,
            s11=s11,
            s21=s21,
            resonance_Hz=detected,
            quality_factor=float(q),
            resonance_shift_Hz=float(
                detected - self.resonator.centre_frequency_Hz
            ),
            gas_composition=composition,
            diagnostics={
                "plasma_permittivity_real": float(eps.real),
                "plasma_permittivity_imag": float(eps.imag),
                "sheath_thickness_m": sheath,
                "sheath_factor": factor,
                "continuous_resonance_Hz": float(resonance),
                "tungsten_fouling_fraction": self.film.fouling_fraction,
                "ideal_maximum_power_sum": maximum_ideal_power,
                "ideal_passivity_check": bool(ideal_passive),
                "measurement_noise_std_db": float(self.noise_std_db),
                "noise_added_to_both_ports": True,
                "simulated": True,
                "gas_identification": False,
            },
        )

