class ReferenceValidator:
    def __init__(self, reference): self.reference=reference
    def validate(self, plasma_state, reactor_state):
        nr=self.reference["electron_density_m3"]; tr=self.reference["electron_temperature_eV"]; pr=self.reference["rf_power_W"]
        gas_ok=(len(reactor_state.gas.fractions)==1 and "Ar" in reactor_state.gas.fractions)
        d_ok=nr[0]<=plasma_state.electron_density_m3<=nr[1]
        t_ok=tr[0]<=plasma_state.electron_temperature_eV<=tr[1]
        p_ok=pr[0]<=reactor_state.rf_power_W<=pr[1]
        return {"density_in_reference_range":d_ok,"temperature_in_reference_range":t_ok,
                "power_in_reference_range":p_ok,"argon_only":gas_ok,
                "all_checks_pass":bool(d_ok and t_ok and p_ok and gas_ok),
                "status":"simulated interval comparison; not experimental validation"}
