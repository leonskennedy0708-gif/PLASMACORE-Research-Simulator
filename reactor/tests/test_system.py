from pathlib import Path
from core.config import load_config
from reactor.system import ReactorSystem

def test_reactor_state():
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root/'config'/'default.yaml')
    reactor = ReactorSystem(cfg)
    assert reactor.state().rf_power_W == 125
    assert reactor.state().pressure_Pa > 0
