
"""PLASMACORE-01 conceptual RF plasma chamber CAD assembly.

Units: millimetres.
This is a preliminary design model, not a fabrication drawing.
"""

from pathlib import Path
import math
import cadquery as cq


def export_basic_chamber(config, output_dir):
    """Build and export a preliminary chamber assembly as STEP and STL."""

    chamber_cfg = config["reactor"]["chamber"]

    # Established project dimensions
    inner_diameter = float(chamber_cfg.get("diameter_m", 0.36)) * 1000
    height = float(chamber_cfg.get("height_m", 0.30)) * 1000
    wall = float(chamber_cfg.get("wall_thickness_m", 0.008)) * 1000

    inner_radius = inner_diameter / 2
    outer_radius = inner_radius + wall

    # Provisional mechanical dimensions
    flange_radius = 220.0
    flange_inner_radius = outer_radius
    flange_thickness = 15.0
    flange_bolt_circle = 202.0
    bolt_diameter = 10.0
    bolt_count = 8

    closure_thickness = 12.0

    # Electrode geometry
    electrode_radius = 70.0
    electrode_thickness = 5.0
    electrode_gap = 60.0
    lower_electrode_z = 105.0
    upper_electrode_z = (
        lower_electrode_z + electrode_thickness + electrode_gap
    )

    if inner_diameter <= 0 or height <= 0 or wall <= 0:
        raise ValueError("Chamber dimensions must be positive.")

    if electrode_radius >= inner_radius:
        raise ValueError("Electrode radius exceeds chamber internal radius.")

    if upper_electrode_z + electrode_thickness > height:
        raise ValueError("Electrodes do not fit inside the chamber.")

    # ---------------------------------------------------------
    # 1. Cylindrical chamber barrel
    # ---------------------------------------------------------

    barrel = (
        cq.Workplane("XY")
        .circle(outer_radius)
        .circle(inner_radius)
        .extrude(height)
    )

    # ---------------------------------------------------------
    # 2. Gas inlet and vacuum pumping ports
    # ---------------------------------------------------------

    ports = [
        {
            "name": "gas_inlet",
            "z": 225.0,
            "outer_radius": 8.0,
            "inner_radius": 5.0,
            "length": 35.0,
        },
        {
            "name": "vacuum_port",
            "z": 75.0,
            "outer_radius": 15.0,
            "inner_radius": 11.0,
            "length": 45.0,
        },
    ]

    port_solids = []

    for port in ports:
        z = port["z"]
        ro = port["outer_radius"]
        ri = port["inner_radius"]
        length = port["length"]

        # Open the chamber wall at the port location.
        wall_opening = (
            cq.Workplane(
                "YZ",
                origin=(inner_radius - 2.0, 0, z)
            )
            .circle(ri)
            .extrude(wall + 4.0)
        )

        barrel = barrel.cut(wall_opening)

        # Hollow radial nozzle.
        nozzle = (
            cq.Workplane(
                "YZ",
                origin=(outer_radius - 1.0, 0, z)
            )
            .circle(ro)
            .circle(ri)
            .extrude(length)
        )

        port_solids.append(nozzle)

    # ---------------------------------------------------------
    # 3. End flanges with bolt holes
    # ---------------------------------------------------------

    bolt_points = []

    for i in range(bolt_count):
        angle = 2.0 * math.pi * i / bolt_count
        bolt_points.append(
            (
                flange_bolt_circle * math.cos(angle),
                flange_bolt_circle * math.sin(angle),
            )
        )

    def make_flange(z_position):
        flange = (
            cq.Workplane("XY")
            .workplane(offset=z_position)
            .circle(flange_radius)
            .circle(flange_inner_radius)
            .extrude(flange_thickness)
        )

        bolt_cutters = (
            cq.Workplane("XY")
            .workplane(offset=z_position - 1.0)
            .pushPoints(bolt_points)
            .circle(bolt_diameter / 2)
            .extrude(flange_thickness + 2.0)
        )

        return flange.cut(bolt_cutters)

    bottom_flange = make_flange(-flange_thickness)
    top_flange = make_flange(height)

    # ---------------------------------------------------------
    # 4. Bottom plate and removable top closure
    # ---------------------------------------------------------

    bottom_closure = (
        cq.Workplane("XY")
        .workplane(offset=-closure_thickness)
        .circle(inner_radius)
        .extrude(closure_thickness)
    )

    top_closure = (
        cq.Workplane("XY")
        .workplane(offset=height + flange_thickness)
        .circle(inner_radius)
        .extrude(closure_thickness)
    )

    # ---------------------------------------------------------
    # 5. Parallel circular RF electrodes
    # ---------------------------------------------------------

    lower_electrode = (
        cq.Workplane("XY")
        .workplane(offset=lower_electrode_z)
        .circle(electrode_radius)
        .extrude(electrode_thickness)
    )

    upper_electrode = (
        cq.Workplane("XY")
        .workplane(offset=upper_electrode_z)
        .circle(electrode_radius)
        .extrude(electrode_thickness)
    )

    # ---------------------------------------------------------
    # 6. Provisional ceramic sensor mounting pad
    # ---------------------------------------------------------

    # Small planar mounting pad on the inner chamber wall.
    # Its dimensions are assumptions, not a finalized chip design.

    sensor_pad = (
        cq.Workplane(
            "YZ",
            origin=(inner_radius - 2.0, 0, 250.0)
        )
        .rect(20.0, 15.0)
        .extrude(2.0)
    )

    # ---------------------------------------------------------
    # 7. Assemble individual components
    # ---------------------------------------------------------

    components = [
        barrel,
        bottom_flange,
        top_flange,
        bottom_closure,
        top_closure,
        lower_electrode,
        upper_electrode,
        sensor_pad,
    ] + port_solids

    assembly = cq.Compound.makeCompound(
        [component.val() for component in components]
    )

    # ---------------------------------------------------------
    # 8. Export
    # ---------------------------------------------------------

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    step_path = output / "plasmacore_chamber_assembly.step"
    stl_path = output / "plasmacore_chamber_assembly.stl"

    cq.exporters.export(assembly, str(step_path))
    cq.exporters.export(
        assembly,
        str(stl_path),
        tolerance=0.1,
        angularTolerance=0.1,
    )

    print("\nPLASMACORE-01 CAD ASSEMBLY")
    print("-----------------------------------")
    print(f"Internal height   : {height:.1f} mm")
    print(f"Wall thickness    : {wall:.1f} mm")
    print(f"Electrode gap     : {electrode_gap:.1f} mm")
    print(f"Components        : {len(components)}")
    print(f"STEP              : {step_path}")
    print(f"STL               : {stl_path}")
    print("-----------------------------------")

    return output
