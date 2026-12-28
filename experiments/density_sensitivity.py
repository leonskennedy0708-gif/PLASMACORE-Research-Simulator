
import csv
import logging
from pathlib import Path

from core.config import load_config
from reactor.system import ReactorSystem
from plasma.global_model import GlobalPlasmaModel

from sensor_chip.resonator import PlanarResonator
from sensor_chip.measurement import MicrowaveSensor
from sensor_chip.contamination import TungstenFilm

from results.inversion import DensityInverter


def main():
    logging.basicConfig(level=logging.INFO)

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config" / "default.yaml")

    # Build the reactor once for all density cases.
    reactor = ReactorSystem(cfg)
    reactor.build()
    reactor_state = reactor.state()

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

    # Five density points covering the target operating range.
    density_cases = [
        1.0e16,
        3.0e16,
        5.0e16,
        7.0e16,
        1.0e17,
    ]

    inverter = DensityInverter(resonator)
    results = []

    for density in density_cases:

        plasma = GlobalPlasmaModel(
            density,
            cfg["plasma"]["electron_temperature_initial_eV"],
        ).solve(reactor_state)

        # Noise disabled for the initial controlled sensitivity study.
        sensor = MicrowaveSensor(
            resonator=resonator,
            frequency_min_Hz=sc["frequency_min_Hz"],
            frequency_max_Hz=sc["frequency_max_Hz"],
            points=sc["points"],
            noise_std_db=0.0,
            random_seed=cfg["project"]["random_seed"],
            film=film,
        )

        measurement = sensor.measure(
            plasma,
            reactor_state.gas.fractions,
        )

        diagnostics = measurement.diagnostics

        inversion = inverter.invert(
            measured_frequency_Hz=diagnostics[
                "continuous_resonance_Hz"
            ],
            collision_frequency_Hz=plasma.collision_frequency_Hz,
            frequency_uncertainty_Hz=(
                measurement.frequency_Hz[1]
                - measurement.frequency_Hz[0]
            ),
            gas_composition=reactor_state.gas.fractions,
            sheath_factor=diagnostics["sheath_factor"],
            film_resonance_fractional_shift=(
                -0.002 * diagnostics["tungsten_fouling_fraction"]
            ),
        )

        recovered = inversion["electron_density_m3"]

        relative_error = (
            abs(recovered - density) / density
        ) * 100.0

        results.append({
            "input_density_m3": density,
            "recovered_density_m3": recovered,
            "relative_error_percent": relative_error,
            "collision_frequency_Hz": plasma.collision_frequency_Hz,
            "continuous_resonance_GHz": (
                diagnostics["continuous_resonance_Hz"] / 1e9
            ),
            "detected_resonance_GHz": (
                measurement.resonance_Hz / 1e9
            ),
            "resonance_shift_MHz": (
                diagnostics["continuous_resonance_Hz"]
                - resonator.centre_frequency_Hz
            ) / 1e6,
            "quality_factor": measurement.quality_factor,
            "sheath_factor": diagnostics["sheath_factor"],
            "optimizer_success": inversion["success"],
        })

    # Export results.
    output_dir = root / "output" / "csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "density_sensitivity.csv"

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

    # Display results.
    print("\nPLASMACORE-01 | DENSITY SENSITIVITY")
    print("-" * 105)

    for result in results:
        print(
            f"Input: {result['input_density_m3']:.3e} | "
            f"Recovered: {result['recovered_density_m3']:.3e} | "
            f"Error: {result['relative_error_percent']:.6f}% | "
            f"Resonance: {result['continuous_resonance_GHz']:.6f} GHz | "
            f"Q: {result['quality_factor']:.3f}"
        )

    print("-" * 105)
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
