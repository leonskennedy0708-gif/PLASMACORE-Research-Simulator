from pathlib import Path
import json
import numpy as np
import pandas as pd

def _safe(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {str(k):_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [_safe(v) for v in x]
    return x

class ResultExporter:
    @staticmethod
    def export_json(data,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(_safe(data),indent=2,allow_nan=False),encoding="utf-8")
        return path
    @staticmethod
    def export_sensor_csv(measurement,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({"frequency_Hz":measurement.frequency_Hz,
                      "S11_real":measurement.s11.real,"S11_imag":measurement.s11.imag,
                      "S11_dB":20*np.log10(np.maximum(np.abs(measurement.s11),1e-15)),
                      "S21_real":measurement.s21.real,"S21_imag":measurement.s21.imag,
                      "S21_dB":20*np.log10(np.maximum(np.abs(measurement.s21),1e-15))}).to_csv(path,index=False)
        return path
