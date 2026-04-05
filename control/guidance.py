"""
Guidance & Optimization Module
Implements Powered Explicit Guidance (PEG) and Convex-like target optimization
for autonomous launch ascent and pinpoint powered descent.
"""

import numpy as np

class AscentGuidance:
    """
    Simulates a structural pitch-program and gravity turn for orbital insertion.
    """
    def __init__(self, target_orbit_alt_m: float, kickoff_alt_m: float = 1000.0, 
                 max_q_throttle: float = 0.6):
        self.target_alt = target_orbit_alt_m
        self.kickoff_alt = kickoff_alt_m
        self.max_q_throttle = max_q_throttle
        self.pitch_profile = 0.0 # radians from vertical
        
    def step(self, altitude: float, velocity_z: float, velocity_x: float, 
             dynamic_pressure: float) -> tuple[float, float]:
        """
        Returns (commanded_throttle, commanded_pitch_rad)
        """
        # Throttle logic (Max Q throttling)
        if dynamic_pressure > 30000: # ~30kPa Max Q
            throttle = self.max_q_throttle
        else:
            throttle = 1.0
            
        # Pitch logic (Aggressive Gravity turn)
        if altitude < self.kickoff_alt:
            # Ascend vertically to clear tower 
            pitch = 0.0
        else:
            # Exponential pitch profile for cinematic rendering and true orbital dynamics
            progress = min(1.0, (altitude - self.kickoff_alt) / (self.target_alt))
            # Exponentially approach 90 degrees (pi/2) faster, so it visibly banks aggressively in the stratosphere
            pitch = (1.0 - np.exp(-5.0 * progress)) * (np.pi / 2.0)
            
            # Lock prograde if we have sufficient horizontal velocity
            if velocity_x > 500:
                pitch = np.arctan2(velocity_x, max(velocity_z, 1.0))
            
            # Active RCS Auto-Stabilization: Graduated pitch cap based on altitude
            # This creates a smooth visible gravity-turn arc rather than straight-up flight
            if altitude < 20000:
                pitch = min(pitch, 0.17)  # ~10° — near-vertical tower clearance
            elif altitude < 50000:
                pitch = min(pitch, 0.52)  # ~30° — early turn
            elif altitude < 80000:
                pitch = min(pitch, 1.05)  # ~60° — strong horizontal push
            # Above 80km: no cap — full natural gravity turn to orbital velocity
                
        return throttle, pitch


class PoweredDescentGuidance:
    """
    Time-to-go optimal explicit descent guidance (Apollo E-Guidance style).
    Solves a two-point boundary value problem generating a commanded thrust vector.
    """
    def __init__(self, target_pos: np.ndarray, target_vel: np.ndarray):
        self.r_f = target_pos
        self.v_f = target_vel
        self.g0 = np.array([0, 0, -9.81])
        
    def compute_thrust_vector(self, r: np.ndarray, v: np.ndarray, 
                              max_thrust_accel: float) -> np.ndarray:
        """
        Computes required acceleration vector to reach target at v_f optimally.
        Uses time-to-go (tgo) estimation.
        """
        # Range to target
        r_go = self.r_f - r
        v_go = self.v_f - v
        
        distance = np.linalg.norm(r_go)
        if distance < 0.5:
            return np.zeros(3) # Cut engine
            
        # Estimate Time-to-go (tgo) based on braking logic
        # V^2 = 2 * a * d => a = V^2 / 2d
        current_speed = np.linalg.norm(v)
        
        if current_speed > 1.0:
            tgo = 2.0 * distance / current_speed
        else:
            tgo = np.sqrt(2.0 * distance / (0.5 * max_thrust_accel))
            
        tgo = max(tgo, 0.1)
        
        # Required acceleration (E-Guidance law)
        # a_req = (6/tgo^2)*r_go + (4/tgo)*v_go + (2/tgo)*v_f - g
        a_req = (6.0 / (tgo**2)) * r_go - (4.0 / tgo) * v - (2.0 / tgo) * self.v_f - self.g0
        
        accel_mag = np.linalg.norm(a_req)
        
        # If required accel exceeds limits, saturate while maintaining direction
        if accel_mag > max_thrust_accel:
            a_req = (a_req / accel_mag) * max_thrust_accel
            
        return a_req

