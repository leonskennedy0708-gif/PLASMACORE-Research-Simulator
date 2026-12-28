
import csv
from pathlib import Path

import numpy as np

from core.config import load_config
from reactor.system import ReactorSystem
from plasma.global_model import GlobalPlasmaModel

from sensor_chip.resonator import PlanarResonator
from sensor_chip.measurement import MicrowaveSensor
from sensor_chip.contamination import TungstenFilm

from results.inversion import DensityInverter


def estimate_measured_resonance(frequency_Hz, s21):
    """
    Estimate resonance from noisy S21 measurements.

    Uses parabolic interpolation around the minimum
    measured S21 magnitude.
    """

    magnitude_squared = np.abs(s21) ** 2
    index = int(np.argmin(magnitude_squared))

    if index == 0 or index == len(magnitude_squared) - 1:
        return float(frequency_Hz[index])

    y1, y2, y3 = magnitude_squared[index - 1:index + 2]

    denominator = y1 - 2.0 * y2 + y3

    if abs(denominator) < 1e-15:
        return float(frequency_Hz[index])

    offset = 0.5 * (y1 - y3) / denominator
    offset = float(np.clip(offset, -1.0, 1.0))

    frequency_step = frequency_Hz[1] - frequency_Hz[0]

    return float(
        frequency_Hz[index] + offset * frequency_step
    )


def main():

    root = Path(__file__).resolve().parents[1]

    cfg = load_config(
        root / "config" / "default.yaml"
    )

    # --------------------------------------------------
    # 1. Reactor initialization
    # --------------------------------------------------

    reactor = ReactorSystem(cfg)
    reactor.build()
    reactor_state = reactor.state()

    # --------------------------------------------------
    # 2. Sensor initialization
    # --------------------------------------------------

    sc = cfg["sensor"]

    resonator = PlanarResonator(
        sc["centre_frequency_Hz"],
        sc["unloaded_Q"],
        sc["external_Q"],
        sc["filling_factor"],
        sc["material"],
        sc["temperature_C"],
    )

    film = TungstenFilm(
        sc["fouling"]["tungsten_thickness_m"],
        protective_factor=(
            0.25
            if sc["fouling"]["mitigation_enabled"]
            else 1.0
        ),
    )

    inverter = DensityInverter(resonator)

    # --------------------------------------------------
    # 3. Experiment parameters
    # --------------------------------------------------

    density_cases = [
        1e16,
        3e16,
        5e16,
        7e16,
        1e17,
    ]

    noise_levels = [
        0.02,
        0.05,
        0.10,
    ]

    collision_multipliers = [
        0.5,
        1.0,
        2.0,
    ]

    repeats = 20

    results = []

    # --------------------------------------------------
    # 4. Execute experiment
    # --------------------------------------------------

    for density in density_cases:

        for collision_multiplier in collision_multipliers:

            # Create a fresh plasma state for each density.
            plasma = GlobalPlasmaModel(
                density,
                cfg["plasma"]["electron_temperature_initial_eV"],
            ).solve(reactor_state)

            actual_collision = (
                plasma.collision_frequency_Hz
                * collision_multiplier
            )

            # Explicitly set the collision frequency for
            # this simulated test condition.
            plasma.collision_frequency_Hz = actual_collision

            for noise_level in noise_levels:

                recovered_values = []
                measured_frequencies = []

                for repeat in range(repeats):

                    sensor = MicrowaveSensor(
                        resonator=resonator,
                        frequency_min_Hz=sc["frequency_min_Hz"],
                        frequency_max_Hz=sc["frequency_max_Hz"],
                        points=sc["points"],
                        noise_std_db=noise_level,
                        random_seed=(
                            1000
                            + repeat
                            + int(density / 1e14)
                            + int(collision_multiplier * 100)
                            + int(noise_level * 1000)
                        ),
                        film=film,
                    )

                    measurement = sensor.measure(
                        plasma,
                        reactor_state.gas.fractions,
                    )

                    diagnostics = measurement.diagnostics

                    # Estimate resonance from ACTUAL noisy S21.
                    measured_resonance = (
                        estimate_measured_resonance(
                            measurement.frequency_Hz,
                            measurement.s21,
                        )
                    )

                    measured_frequencies.append(
                        measured_resonance
                    )

                    # Inversion uses the estimated resonance,
                    # not the ideal continuous resonance.
                    inversion = inverter.invert(
                        measured_frequency_Hz=measured_resonance,
                        collision_frequency_Hz=actual_collision,
                        frequency_uncertainty_Hz=(
                            measurement.frequency_Hz[1]
                            - measurement.frequency_Hz[0]
                        ),
                        gas_composition=(
                            reactor_state.gas.fractions
                        ),
                        sheath_factor=diagnostics[
                            "sheath_factor"
                        ],
                        film_resonance_fractional_shift=(
                            -0.002
                            * diagnostics[
                                "tungsten_fouling_fraction"
                            ]
                        ),
                    )

                    recovered_values.append(
                        inversion["electron_density_m3"]
                    )

                # --------------------------------------------------
                # 5. Statistical analysis
                # --------------------------------------------------

                recovered = np.asarray(recovered_values)

                mean_density = float(
                    np.mean(recovered)
                )

                std_density = float(
                    np.std(recovered, ddof=1)
                )

                mean_frequency = float(
                    np.mean(measured_frequencies)
                )

                frequency_std = float(
                    np.std(measured_frequencies, ddof=1)
                )

                mean_error = (
                    (mean_density - density) / density
                ) * 100.0

                repeatability_cv = (
                    std_density / mean_density * 100.0
                )

                results.append({

                    "input_density_m3": density,

                    "noise_std_db": noise_level,

                    "collision_multiplier": collision_multiplier,

                    "collision_frequency_Hz": actual_collision,

                    "repeats": repeats,

                    "mean_recovered_density_m3": mean_density,

                    "std_recovered_density_m3": std_density,

                    "mean_error_percent": mean_error,

                    "repeatability_cv_percent": repeatability_cv,

                    "mean_measured_resonance_Hz": mean_frequency,

                    "resonance_std_Hz": frequency_std,

                })

    # --------------------------------------------------
    # 6. Export CSV
    # --------------------------------------------------

    output_dir = root / "output" / "csv"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir / "sensor_robustness.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # 7. Display results
    # --------------------------------------------------

    print("\nPLASMACORE-01 | EXPERIMENT 02")
    print("SENSOR ROBUSTNESS ANALYSIS")

    print("-" * 110)

    for row in results:

        print(
            f"Density={row['input_density_m3']:.2e} | "
            f"Noise={row['noise_std_db']:.2f} dB | "
            f"Collision x{row['collision_multiplier']:.1f} | "
            f"Mean error={row['mean_error_percent']:.5f}% | "
            f"CV={row['repeatability_cv_percent']:.5f}% | "
            f"Frequency SD={row['resonance_std_Hz']:.2f} Hz"
        )

    print("-" * 110)

    print(
        f"Total test conditions: {len(results)}"
    )

    print(
        f"Total measurements: {len(results) * repeats}"
    )

    print(
        f"Results saved to: {output_file}"
    )


if __name__ == "__main__":
    main()
