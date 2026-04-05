"""
Advanced Propulsion Thermodynamics
Models blowdown tank ullage cycles, engine turbo-pump spool lag, and dynamic Isp.
"""

import numpy as np

class RocketEngine:
    def __init__(self, max_vacuum_thrust: float, max_isp: float, 
                 propellant_mass_initial: float, dry_mass: float):
        self.max_vac_thrust = max_vacuum_thrust
        self.max_isp = max_isp
        self.propellant_mass_initial = propellant_mass_initial
        self.propellant_mass = propellant_mass_initial
        self.dry_mass = dry_mass
        
        # Engine dynamics
        self.current_throttle = 0.0
        self.throttle_command = 0.0
        # Time constant for spooling up/down typical of turbopumps
        self.spool_time_constant = 0.6  
        
        # Blowdown configuration
        self.initial_tank_pressure = 4.0e6  # 40 bar
        self.ullage_volume_initial = 1.5    # m^3 buffer gas
        self.propellant_density = 1000.0    # average density
        
    def step(self, commanded_throttle: float, ambient_pressure_pa: float, dt: float) -> tuple[float, float, float]:
        """
        Step engine dynamics physics.
        Returns: (actual_thrust_N, current_isp_s, mass_flow_rate_kg_s)
        """
        self.throttle_command = np.clip(commanded_throttle, 0.0, 1.0)
        
        # First order low-pass filter representing turbo-pump spool inertia
        alpha = 1.0 - np.exp(-dt / self.spool_time_constant)
        self.current_throttle += (self.throttle_command - self.current_throttle) * alpha
        
        if self.propellant_mass <= 0.001:
            self.current_throttle = 0.0
            return 0.0, 0.0, 0.0
            
        # Blowdown thermodynamics (isothermal approximation to gas expansion)
        v_prop_current = self.propellant_mass / self.propellant_density
        v_prop_initial = self.propellant_mass_initial / self.propellant_density
        
        current_ullage_volume = self.ullage_volume_initial + (v_prop_initial - v_prop_current)
        current_tank_pressure = self.initial_tank_pressure * (self.ullage_volume_initial / current_ullage_volume)
        
        # Pressure decay limits thrust (Disabled for Turbopump-fed engines)
        pressure_ratio = 1.0
        
        # Isp degrades in atmosphere due to back-pressure choking the nozzle expansion
        isp_degradation = 1.0 - (ambient_pressure_pa / 101325.0) * 0.15 
        current_isp = self.max_isp * isp_degradation * (0.8 + 0.2 * pressure_ratio)
        
        dynamic_max_thrust = self.max_vac_thrust * pressure_ratio
        actual_thrust = dynamic_max_thrust * self.current_throttle
        
        mdot = actual_thrust / (current_isp * 9.80665) if current_isp > 0 else 0.0
        
        self.propellant_mass -= mdot * dt
        self.propellant_mass = max(0.0, self.propellant_mass)
        
        return actual_thrust, current_isp, mdot

    @property
    def total_mass(self) -> float:
        return self.dry_mass + self.propellant_mass
