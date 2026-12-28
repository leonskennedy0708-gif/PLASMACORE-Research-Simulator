from core.data_models import GasComposition, ReactorState
from .geometry import ReactorGeometry
from .electrical import RFGenerator, DCSupply, MatchingNetwork

class ReactorSystem:
    def __init__(self, config):
        c = config["reactor"]
        chamber, elec, rf, dc, vac = c["chamber"], c["electrodes"], c["rf"], c["dc"], c["vacuum"]
        self.geometry = ReactorGeometry(
            diameter_m=chamber["diameter_m"], height_m=chamber["height_m"],
            electrode_radius_m=elec["radius_m"], electrode_gap_m=elec["gap_m"],
            wall_thickness_m=chamber["wall_thickness_m"])
        self.rf = RFGenerator(rf["frequency_Hz"], rf["power_W"], rf["maximum_power_W"])
        self.dc = DCSupply(dc["voltage_V"], dc["maximum_voltage_V"], dc["maximum_current_A"])
        self.matching = MatchingNetwork()
        self.pressure_Pa = vac["pressure_mbar"] * 100.0
        self.gas = GasComposition(c["gas"]["composition"])

    def build(self):
        return {"volume_m3": self.geometry.volume_m3,
                "electrode_area_m2": self.geometry.electrode_area_m2,
                "electrode_gap_m": self.geometry.electrode_gap_m,
                "matching_network": "idealized"}

    def set_rf_power(self, power_W):
        self.rf.set_power(power_W)

    def state(self):
        return ReactorState(
            pressure_Pa=self.pressure_Pa, gas_temperature_K=300.0,
            rf_frequency_Hz=self.rf.frequency_Hz,
            rf_power_W=self.rf.power_W*self.matching.matched_power_fraction(),
            electrode_gap_m=self.geometry.electrode_gap_m,
            dc_voltage_V=self.dc.voltage_V, dc_current_A=0.0, gas=self.gas)
