# PLASMACORE-01 Research Simulator

A modular, reduced-order simulation project for an RF capacitively coupled plasma reactor and a ceramic microwave sensor.

## Open in VS Code
1. Extract this ZIP.
2. In VS Code choose **File → Open Folder** and select `PLASMACORE_Research_Simulator`.
3. Open the integrated terminal in that folder.

## Recommended Python
Python 3.11 or 3.12. CadQuery support can lag behind the newest Python versions.

## Install
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If `py -3.12` is unavailable, install Python 3.12 first or use an installed compatible interpreter.

## First run
```powershell
python main.py --no-cad
```

Optional reduced axisymmetric field:
```powershell
python main.py --fluid --no-cad
```

Optional CAD dependencies:
```powershell
pip install -r requirements-cad.txt
python main.py --cad
```

## Tests
```powershell
python -m pytest -q
```

## Packages
- `core`: shared constants, data models, configuration
- `reactor`: chamber, RF/DC supplies, gas and vacuum models
- `plasma`: reduced global model and optional axisymmetric profile
- `sensor_chip`: ceramic resonator, Drude loading, S-parameters and fouling
- `results`: inversion, filtering, forecasting, validation and export
- `model3d`: optional CadQuery CAD export
- `visualization`: Matplotlib figures

## Scientific limitations
This is a research-oriented **reduced-order simulation**, not a validated multiphysics solver. Collision data are explicitly approximate analytical surrogates. The 2D field is a normalized illustrative profile, not a self-consistent plasma-fluid solution. The microwave resonator is an equivalent-response model, not a full-wave electromagnetic solution. WF6/H2 deposition chemistry is not solved. Replace the surrogate data and calibrate the sensor before using numerical results as experimental predictions.

All generated outputs are labelled as simulated. Resonance alone does not identify gas composition. A single chip provides a local field-weighted measurement, not a complete radial plasma profile.
