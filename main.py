import argparse
import logging
from pathlib import Path
import numpy as np

from core.config import load_config
from reactor.system import ReactorSystem
from plasma.global_model import GlobalPlasmaModel
from plasma.fluid_2d import AxisymmetricFluidModel
from plasma.validity import assess_fluid_validity
from sensor_chip.resonator import PlanarResonator
from sensor_chip.measurement import MicrowaveSensor
from sensor_chip.contamination import TungstenFilm
from results.inversion import DensityInverter
from results.validation import ReferenceValidator
from results.export import ResultExporter
from visualization.plots import plot_sparameters, plot_density, plot_forecast

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-cad",action="store_true",help="Skip optional CAD (default).")
    parser.add_argument("--cad",action="store_true",help="Export optional CadQuery chamber model.")
    parser.add_argument("--fluid",action="store_true",help="Generate illustrative axisymmetric profile.")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    root=Path(__file__).resolve().parent
    cfg=load_config(root/"config"/"default.yaml")
    out=root/cfg["project"]["output_directory"]
    for folder in ("figures","csv","json","geometry"): (out/folder).mkdir(parents=True,exist_ok=True)

    reactor=ReactorSystem(cfg)
    reactor_info=reactor.build()
    rs=reactor.state()
    plasma=GlobalPlasmaModel(cfg["plasma"]["electron_density_initial_m3"],
                             cfg["plasma"]["electron_temperature_initial_eV"]).solve(rs)

    sc=cfg["sensor"]
    resonator=PlanarResonator(sc["centre_frequency_Hz"],sc["unloaded_Q"],sc["external_Q"],
                              sc["filling_factor"],sc["material"],sc["temperature_C"])
    film=TungstenFilm(sc["fouling"]["tungsten_thickness_m"],
                      protective_factor=0.25 if sc["fouling"]["mitigation_enabled"] else 1.0)
    sensor=MicrowaveSensor(resonator,sc["frequency_min_Hz"],sc["frequency_max_Hz"],
                           sc["points"],sc["noise_std_db"],cfg["project"]["random_seed"],film)
    measurement=sensor.measure(plasma,rs.gas.fractions)

    # Density inversion using the same forward model as the sensor.
    inverter = DensityInverter(resonator)
    sensor_diagnostics = measurement.diagnostics

    inversion = inverter.invert(
        measured_frequency_Hz=sensor_diagnostics[
            "continuous_resonance_Hz"
        ],
        collision_frequency_Hz=plasma.collision_frequency_Hz,
        frequency_uncertainty_Hz=(
            measurement.frequency_Hz[1]
            - measurement.frequency_Hz[0]
        ),
        gas_composition=rs.gas.fractions,
        sheath_factor=sensor_diagnostics["sheath_factor"],
        film_resonance_fractional_shift=(
            -0.002
            * sensor_diagnostics["tungsten_fouling_fraction"]
        ),
    )

    # Compare simulated plasma values with configured reference intervals.
    validation = ReferenceValidator(
        cfg["reference"]
    ).validate(plasma, rs)

    # Optional illustrative fluid profile.
    field = None
    validity = None

    if args.fluid:
        fc = cfg["plasma"]["fluid"]

        fluid = AxisymmetricFluidModel(
            fc["radial_cells"],
            fc["axial_cells"],
            cfg["reactor"]["electrodes"]["radius_m"],
            rs.electrode_gap_m,
        )

        field = fluid.solve(plasma)

        validity = assess_fluid_validity(
            plasma,
            rs,
            min(fluid.dr, fluid.dz),
        )

        plot_density(
            field,
            out / "figures",
            cfg["visualization"]["dpi"],
        )


    # Clearly synthetic time series for exercising the forecast plotting path.
    t=np.arange(0,cfg["simulation"]["duration_s"]+1e-12,cfg["simulation"]["time_step_s"])
    truth=plasma.electron_density_m3*(1+0.02*np.sin(2*np.pi*t/max(t[-1],1e-9)))
    rng=np.random.default_rng(cfg["project"]["random_seed"])
    measured=truth*(1+rng.normal(0,0.005,len(t)))
    predicted=np.full_like(truth,truth[0])
    plot_forecast(t,truth,measured,predicted,out/"figures",cfg["visualization"]["dpi"])

    summary={"status":"SIMULATED","reactor":reactor_info,
             "plasma":{"electron_density_m3":plasma.electron_density_m3,
                       "electron_temperature_eV":plasma.electron_temperature_eV,
                       "plasma_frequency_Hz":plasma.plasma_frequency_Hz,
                       "collision_frequency_Hz":plasma.collision_frequency_Hz,
                       "diagnostics":plasma.diagnostics},
             "sensor":{"resonance_Hz":measurement.resonance_Hz,
                       "quality_factor":measurement.quality_factor,
                       "resonance_shift_Hz":measurement.resonance_shift_Hz,
                       "diagnostics":measurement.diagnostics},
             "inversion":inversion,"reference_interval_comparison":validation,
             "fluid_validity_screening":validity,
             "gas_composition":rs.gas.fractions,
             "scientific_status":"Reduced-order simulation; not experimentally validated."}
    ResultExporter.export_json(summary,out/"json"/"simulation_summary.json")

    if args.cad:
        from model3d.chamber import export_basic_chamber
        export_basic_chamber(cfg,out/"geometry")

    logging.info("Completed. Outputs saved to %s",out)
    logging.info("Detected resonance: %.6f GHz",measurement.resonance_Hz/1e9)
    logging.info("Electron density: %.4e m^-3",plasma.electron_density_m3)

if __name__=="__main__":
    main()
