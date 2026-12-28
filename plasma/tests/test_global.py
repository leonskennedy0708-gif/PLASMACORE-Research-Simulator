from core.data_models import GasComposition, ReactorState
from plasma.global_model import GlobalPlasmaModel

def test_global_model():
    state=ReactorState(0.07,300,13.56e6,125,0.06,0,0,GasComposition({"Ar":1}))
    result=GlobalPlasmaModel().solve(state)
    assert result.electron_density_m3 > 0
    assert result.electron_temperature_eV > 0
