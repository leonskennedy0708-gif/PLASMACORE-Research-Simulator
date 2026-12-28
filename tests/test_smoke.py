from pathlib import Path
from core.config import load_config
from reactor.system import ReactorSystem
from plasma.global_model import GlobalPlasmaModel
from sensor_chip.measurement import MicrowaveSensor
from core.data_models import PlasmaState

def test_smoke():
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(root/"config"/"default.yaml")
    reactor=ReactorSystem(cfg)
    state=reactor.state()
    plasma=GlobalPlasmaModel().solve(state)
    assert plasma.electron_density_m3>0
    measurement=MicrowaveSensor(points=201).measure(plasma,state.gas.fractions)
    assert measurement.resonance_Hz>0
