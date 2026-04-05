"""
Advanced Aerodynamics Modeling
Handles speed of sound calculations, Transonic wave drag compression mapping,
and multi-axis Angle of Attack force correlations.
"""

import numpy as np

def speed_of_sound(temperature_c: float) -> float:
    """Speed of sound in air (m/s) based on ambient temperature."""
    # Specific heat ratio for standard air
    GAMMA = 1.4
    # Specific gas constant for dry air
    R = 287.05
    T_k = max(temperature_c + 273.15, 1.0)
    return np.sqrt(GAMMA * R * T_k)

def compute_mach(velocity_mag: float, temperature_c: float) -> float:
    a = speed_of_sound(temperature_c)
    return velocity_mag / a

def compute_drag_coefficient(mach: float, alpha_rad: float) -> float:
    """
    Empirical drag curve tracking Subsonic -> Transonic shockwave -> Supersonic.
    Includes lift-induced drag mapping to the Angle of Attack.
    """
    # Parasitic drag base profile
    cd0 = 0.45 
    
    # Prandtl-Glauert singularity / Wave Drag mapping
    cd_wave = 0.0
    if 0.8 <= mach < 1.05:
        # Violent drag rise at sound barrier (Mach 0.8 to 1.05)
        cd_wave = 0.95 * ((mach - 0.8) / 0.25)
    elif 1.05 <= mach < 3.0:
        # Supersonic drag decay mapping to 1/sqrt(M^2 - 1) behavior empirically
        cd_wave = 0.95 * np.exp(-1.5 * (mach - 1.05))
    elif mach >= 3.0:
        cd_wave = 0.05
        
    # Drag induction (cross-sectional profiling during high angle of attack)
    cd_induced = 1.8 * np.sin(alpha_rad)**2
    
    return cd0 + cd_wave + cd_induced

def compute_aero_forces_and_torques(v_air_body: np.ndarray, rho: float, 
                                    ref_area: float, length: float, 
                                    temperature_c: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (Force_body, Torque_body) given the velocity of the air relative to the body.
    v_air_body: 3D vector [u, v, w] in body frame
    """
    airspeed = np.linalg.norm(v_air_body)
    if airspeed < 0.1:
        return np.zeros(3), np.zeros(3)

    # Angle of attack calculation (pitch/yaw planes)
    u, v, w = v_air_body
    
    # Angle of attack relative to longitudinal axis (+Z is typically longitudinal)
    # Let's assume +Z is nose, X and Y are lateral
    # If the rocket travels perfectly through the air +Z, u=v=0, w=airspeed
    
    alpha = np.arccos(max(-1.0, min(1.0, w / airspeed))) if airspeed > 0 else 0.0
    
    mach = compute_mach(airspeed, temperature_c)
    cd = compute_drag_coefficient(mach, alpha)
    
    # Dynamic pressure (q)
    q = 0.5 * rho * airspeed**2
    
    # Drag force directs opposite to airflow velocity
    force_dir = -v_air_body / airspeed
    f_drag = q * ref_area * cd * force_dir
    
    # Center of Pressure (CP) tends to shift with Mach, but let's assume it's fixed 
    # slightly behind the center of mass for passive stability margin.
    # We will simulate the aerodynamic resting torque from CP/CG misalignment in rocket.py
    # For now, just return baseline damping torques
    t_aero_damping = np.zeros(3)
    
    return f_drag, t_aero_damping
