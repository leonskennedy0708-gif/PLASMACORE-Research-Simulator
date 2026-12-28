from results.forecasting import KalmanDensityFilter, DensityForecaster
from results.export import ResultExporter
import numpy as np

def test_filter():
    f=KalmanDensityFilter(3e16)
    assert f.update(3.1e16,0.1)["density_m3"]>0

def test_export(tmp_path):
    p=ResultExporter.export_json({"x":np.float64(2)},tmp_path/"x.json")
    assert p.exists()
