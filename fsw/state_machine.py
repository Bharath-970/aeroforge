"""
Flight Software (FSW) Stateful routing.
Enforces deterministic sequence architectures preventing procedural race conditions.
"""

from enum import Enum, auto

class FlightState(Enum):
    PRE_LAUNCH = auto()
    ASCENT_GRAVITY_TURN = auto()
    MECO_AND_SEPARATION = auto()   # Main Engine Cut-Off
    ORBITAL_FREE_FALL = auto()
    TRANS_MARTIAN_INJECTION = auto() # Slingshot Interplanetary Transfer
    CONJUNCTION_EVASION = auto()
    DEORBIT_BURN = auto()
    TERMINAL_LANDING = auto()
    TOUCHDOWN = auto()

class FSWController:
    """
    Manages the transitions across the primary mission flight plan.
    """
    def __init__(self):
        self.state = FlightState.PRE_LAUNCH
        
    def transition(self, target_state: FlightState):
        """Standard FSW transition logger"""
        print(f"[FSW] Transitioning {self.state.name} -> {target_state.name}")
        self.state = target_state
        
    def check_conditions(self, telemetry: dict):
        """
        Dynamically routes states based on telemetry conditions avoiding while-loops.
        """
        alt = telemetry.get("alt", 0.0)
        vz = telemetry.get("vz", 0.0)
        fuel = telemetry.get("fuel", 0.0)
        
        if self.state == FlightState.PRE_LAUNCH and fuel > 0:
            self.transition(FlightState.ASCENT_GRAVITY_TURN)
            
        elif self.state == FlightState.ASCENT_GRAVITY_TURN and telemetry.get("vx", 0.0) > 7800:
            # Reached true orbital velocity (7.8 km/s)
            self.transition(FlightState.MECO_AND_SEPARATION)
            
        elif self.state == FlightState.MECO_AND_SEPARATION:
            self.transition(FlightState.ORBITAL_FREE_FALL)
            
        elif self.state == FlightState.ORBITAL_FREE_FALL and telemetry.get("pos_x", 0.0) > 5000000:
            # Traveled 5,000km in low orbit. Execute TMI Slingshot!
            self.transition(FlightState.TRANS_MARTIAN_INJECTION)
            
        elif self.state == FlightState.TRANS_MARTIAN_INJECTION and fuel <= 0:
            # TMI complete, fuel exhausted, now coast to Mars indefinitely
            pass  # Stay in TMI - no further automatic transitions needed
            
        elif self.state == FlightState.DEORBIT_BURN and alt < 5000:
            self.transition(FlightState.TERMINAL_LANDING)
            
        elif self.state == FlightState.TERMINAL_LANDING and alt < 5 and abs(vz) < 2.0:
            self.transition(FlightState.TOUCHDOWN)
            
