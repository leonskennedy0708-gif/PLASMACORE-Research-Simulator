from core.data_models import PlasmaState
from sensor_chip.measurement import MicrowaveSensor

def test_sensor_response():
    plasma=PlasmaState(3e16,1.2,3e16,1e19,1e9,1e8)
    result=MicrowaveSensor(points=401).measure(plasma, {"Ar":1})
    assert len(result.s11)==401
    assert result.resonance_Hz>0
    assert result.quality_factor>0
