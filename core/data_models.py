
from dataclasses import dataclass, field as dc_field
import numpy as np


@dataclass
class GasComposition:
    fractions: dict

    def __post_init__(self):
        if not self.fractions or any(v < 0 for v in self.fractions.values()):
            raise ValueError("Gas fractions must be non-negative and non-empty.")

        total = sum(self.fractions.values())

        if total <= 0:
            raise ValueError("Gas fractions must sum to a positive value.")

        self.fractions = {
            k: float(v / total) for k, v in self.fractions.items()
        }


@dataclass
class ReactorState:
    pressure_Pa: float
    gas_temperature_K: float
    rf_frequency_Hz: float
    rf_power_W: float
    electrode_gap_m: float
    dc_voltage_V: float
    dc_current_A: float
    gas: GasComposition


@dataclass
class PlasmaState:
    electron_density_m3: float
    electron_temperature_eV: float
    ion_density_m3: float
    neutral_density_m3: float
    plasma_frequency_Hz: float
    collision_frequency_Hz: float
    sheath_voltage_V: float = 0.0
    diagnostics: dict = dc_field(default_factory=dict)
    simulated: bool = True


@dataclass
class PlasmaField:
    r_m: np.ndarray
    z_m: np.ndarray
    electron_density_m3: np.ndarray
    electron_temperature_eV: np.ndarray


@dataclass
class SensorMeasurement:
    frequency_Hz: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    resonance_Hz: float
    quality_factor: float
    resonance_shift_Hz: float
    gas_composition: dict = dc_field(default_factory=dict)
    diagnostics: dict = dc_field(default_factory=dict)
    simulated: bool = True


@dataclass
class SimulationResult:
    reactor: ReactorState
    plasma: PlasmaState
    sensor: SensorMeasurement
    field: PlasmaField | None = None
    metadata: dict = dc_field(default_factory=dict)
