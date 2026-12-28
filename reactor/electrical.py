from dataclasses import dataclass

@dataclass
class RFGenerator:
    frequency_Hz: float
    power_W: float
    maximum_power_W: float
    def set_power(self, power_W):
        if not 0 <= power_W <= self.maximum_power_W:
            raise ValueError("RF power outside configured limits.")
        self.power_W = float(power_W)

@dataclass
class DCSupply:
    voltage_V: float
    maximum_voltage_V: float
    maximum_current_A: float
    def set_voltage(self, voltage_V):
        if abs(voltage_V) > self.maximum_voltage_V:
            raise ValueError("DC voltage exceeds configured limit.")
        self.voltage_V = float(voltage_V)

@dataclass
class MatchingNetwork:
    enabled: bool = True
    def matched_power_fraction(self):
        # Idealized abstraction; not a circuit-level matching solver.
        return 1.0 if self.enabled else 0.8
