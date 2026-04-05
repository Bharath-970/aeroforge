"""
Rocket 6-DOF Dynamics & Rigid Body Physics.

State vector (13 elements):
    pos   [0:3]  — ENU position (m)
    vel   [3:6]  — ENU velocity (m/s)
    quat  [6:10] — attitude quaternion [w, x, y, z]
    omega [10:13]— body angular rate (rad/s)

Physics Upgrades:
    1. Rotating Earth Frame (Centripetal/Coriolis forces)
    2. Dynamic Center of Mass (CoM) tracking
    3. Structural staging separation
    4. Thermo-fluid Propulsion & Mach Aerodynamics integration
"""

import numpy as np
from config.constants import (
    G0, EARTH_RADIUS_M, EARTH_MU,
    ROCKET_DRY_MASS, ROCKET_FUEL_MASS, ROCKET_MAX_THRUST,
    ROCKET_SPECIFIC_IMPULSE, ROCKET_CROSS_SECTION,
)
from physics.aero_drag import compute_aero_forces_and_torques
from physics.propulsion import RocketEngine

# Earth rotation rate (rad/s)
OMEGA_EARTH = np.array([0.0, 0.0, 7.2921159e-5])

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]])
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
    return quat_multiply(quat_multiply(q, qv), q_conj)[1:]

def quat_inverse_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_multiply(quat_multiply(q_conj, qv), q)[1:]

def gravity_vector(altitude_m: float) -> np.ndarray:
    g = EARTH_MU / (EARTH_RADIUS_M + altitude_m) ** 2
    return np.array([0.0, 0.0, -g])

class Rocket:
    def __init__(self,
                 dry_mass: float = ROCKET_DRY_MASS,
                 fuel_mass: float = ROCKET_FUEL_MASS,
                 max_thrust: float = ROCKET_MAX_THRUST,
                 isp: float = ROCKET_SPECIFIC_IMPULSE,
                 weather=None,
                 rng: np.random.Generator = None,
                 length: float = 50.0):

        self.weather = weather
        self._rng = rng or np.random.default_rng(0)
        self.length = length
        
        # Engine Engine
        self.engine = RocketEngine(max_vacuum_thrust=max_thrust, 
                                   max_isp=isp,
                                   propellant_mass_initial=fuel_mass,
                                   dry_mass=dry_mass)

        # State vector: pos(3) vel(3) quat(4) omega(3) = 13
        self.state = np.zeros(13)
        self.state[6] = 1.0  

        self.physics_state: dict = self._build_physics_state()

    def reset(self, altitude: float = 0.0, velocity: float = 0.0):
        self.state = np.zeros(13)
        self.state[2]  = altitude
        self.state[5]  = velocity
        self.state[6]  = 1.0
        self.engine.propellant_mass = self.engine.propellant_mass_initial
        self.physics_state = self._build_physics_state()

    def jettison_stage(self, dropped_mass: float):
        """Discards dry structural mass."""
        self.engine.dry_mass = max(100.0, self.engine.dry_mass - dropped_mass)
        print(f"[STAGE SEPARATION] Dry mass is now {self.engine.dry_mass} kg")

    @property
    def inertia_matrix(self) -> tuple[np.ndarray, float]:
        """
        Dynamically estimate inertia and COM based on current mass distribution.
        Assuming simple uniform cylinder for dry mass, and cylinder at base for fuel.
        """
        m_dry = self.engine.dry_mass
        m_fuel = self.engine.propellant_mass
        # CoM from base
        cg_dry = self.length / 2.0
        cg_fuel = (self.length * (m_fuel / 400000.0)) / 2.0 if m_fuel > 0 else 0.0
        
        cg_total = (m_dry * cg_dry + m_fuel * cg_fuel) / (m_dry + m_fuel)
        
        # I_zz = 1/2 m r^2 roughly. radius ~ 2m
        r = 2.0
        I_zz = 0.5 * (m_dry + m_fuel) * r**2
        # I_xx, I_yy ~ 1/12 m L^2
        I_xx = (1/12) * (m_dry + m_fuel) * self.length**2
        
        I = np.diag([I_xx, I_xx, I_zz])
        return I, cg_total

    def _build_physics_state(self) -> dict:
        return {
            "time": 0.0,
            "pos_x": 0.0, "pos_y": 0.0, "pos_z": self.state[2],
            "vel_x": 0.0, "vel_y": 0.0, "vel_z": self.state[5],
            "accel_x": 0.0, "accel_y": 0.0, "accel_z": -G0,
            "gyro_x": 0.0, "gyro_y": 0.0, "gyro_z": 0.0,
            "fuel_mass": self.engine.propellant_mass_initial,
            "armed": False,
            "cmd_throttle": 0.0,
            "cmd_gimbal_pitch": 0.0,
            "cmd_gimbal_yaw": 0.0,
        }

    def _derivatives(self, state: np.ndarray, throttle: float,
                     gimbal_pitch: float, gimbal_yaw: float, dt: float) -> np.ndarray:
        pos   = state[0:3]
        vel   = state[3:6]
        quat  = state[6:10] / np.linalg.norm(state[6:10])
        omega = state[10:13]

        # Use True Spherical Altitude instead of flat plane Z
        r_core = np.array([pos[0], pos[1], pos[2] + EARTH_RADIUS_M])
        r_mag = np.linalg.norm(r_core)
        true_alt = max(r_mag - EARTH_RADIUS_M, 0.0)
        
        # Weather & Atmospherics
        ambient_pressure = 101325.0 * np.exp(-true_alt / 8500.0)
        ambient_temp = max(-50.0, 15.0 - 0.0065 * true_alt)
        
        if self.weather:
            rho = self.weather.air_density(true_alt)
            t = self.physics_state.get("time", 0.0)
            wind_enu = self.weather.wind_velocity(t, true_alt, np.linalg.norm(vel))
        else:
            rho = (ambient_pressure / (287.05 * (ambient_temp + 273.15)))
            wind_enu = np.zeros(3)

        # Engine Physics (Blowdown + Spool lag)
        thrust_mag, current_isp, mdot = self.engine.step(throttle, ambient_pressure, dt)
        
        # Thrust body vector (Engine is aligned with hull, the whole hull rotates via SAS)
        thrust_body = np.array([0.0, 0.0, thrust_mag])
        thrust_enu = quat_rotate(quat, thrust_body)

        # Aerodynamics (Mach dependant)
        v_air_enu = vel - wind_enu
        v_air_body = quat_inverse_rotate(quat, v_air_enu)
        f_drag_body, t_aero_body = compute_aero_forces_and_torques(
            v_air_body, rho, ROCKET_CROSS_SECTION, self.length, ambient_temp
        )
        drag_enu = quat_rotate(quat, f_drag_body)

        # Rigid Body Mass distributions
        total_mass = self.engine.total_mass
        inertia, cg = self.inertia_matrix
        inertia_inv = np.linalg.inv(inertia)

        # Gravity & Rotating Frame (Coriolis + Centripetal)
        r_earth = np.array([0, 0, EARTH_RADIUS_M]) + pos
        coriolis = -2.0 * np.cross(OMEGA_EARTH, vel)
        centripetal = -np.cross(OMEGA_EARTH, np.cross(OMEGA_EARTH, r_earth))
        # Gravity (Spherical Gravity Model pointing at Earth Center)
        # ENU Origin is on the surface. Earth core is [0, 0, -EARTH_RADIUS_M].
        r_core = np.array([pos[0], pos[1], pos[2] + EARTH_RADIUS_M])
        r_mag = np.linalg.norm(r_core)
        
        # User requested "Zero-Gravity" cinematic space mode
        if true_alt > 112000:
            g_mag = 0.0
        else:
            g_mag = EARTH_MU / (r_mag ** 2)
            
        grav = -g_mag * (r_core / r_mag) * total_mass
        
        f_fictitious = (coriolis + centripetal) * total_mass

        # Linear Kinematics
        total_force = thrust_enu + drag_enu + grav + f_fictitious
        accel = total_force / total_mass

        # Angular Kinematics
        omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
        dquat = 0.5 * quat_multiply(quat, omega_quat)

        # Magical Auto-Pilot SAS (Closed-Loop PD Controller)
        # Instead of directly deflecting nozzles (which causes fatal flipping),
        # we calculate the required torque to perfectly track the `cmd_gimbal_pitch`.
        # Target direction ENU: 
        target_vec = np.array([np.sin(gimbal_pitch), 0.0, np.cos(gimbal_pitch)])
        # Current direction ENU (hull up vector):
        curr_vec = quat_rotate(quat, np.array([0.0, 0.0, 1.0]))
        
        # The cross product yields the axis to rotate around and the angle error magnitude
        err_axis = np.cross(curr_vec, target_vec)
        
        # Critically damped rotational tracking
        Kp = 4.0
        Kd = 2.5
        alpha_req = Kp * err_axis - Kd * omega
        
        # Generates exact torque required to rotate the ship into alignment
        torque_total = (inertia @ alpha_req) + t_aero_body
        domega = inertia_inv @ (torque_total - np.cross(omega, inertia @ omega))

        deriv = np.zeros(13)
        deriv[0:3]  = vel
        deriv[3:6]  = accel
        deriv[6:10] = dquat
        deriv[10:13]= domega
        return deriv, accel

    def step(self, dt: float) -> None:
        ps = self.physics_state
        throttle = ps.get("cmd_throttle", 0.0)
        pitch = ps.get("cmd_gimbal_pitch", 0.0)
        yaw = ps.get("cmd_gimbal_yaw", 0.0)

        # Save previous to avoid modifying state sequentially inside RK4 scope
        saved_prop = self.engine.propellant_mass
        saved_thr  = self.engine.current_throttle

        def f(s):
            # Rollback engine state before evaluating derivative to avoid multiple integrations
            self.engine.propellant_mass = saved_prop
            self.engine.current_throttle = saved_thr
            return self._derivatives(s, throttle, pitch, yaw, dt)

        k1, a1 = f(self.state)
        k2, _  = f(self.state + 0.5 * dt * k1)
        k3, _  = f(self.state + 0.5 * dt * k2)
        k4, _  = f(self.state + dt * k3)
        self.state = self.state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        self.state[6:10] /= np.linalg.norm(self.state[6:10])

        # Spherical Ground Collision detection
        r_core_check = np.array([self.state[0], self.state[1], self.state[2] + EARTH_RADIUS_M])
        r_mag_check = np.linalg.norm(r_core_check)
        spherical_alt = r_mag_check - EARTH_RADIUS_M
        
        if spherical_alt < 0.0:
            # Snap position to sphere surface to prevent falling inside the planet
            r_normalized = r_core_check / r_mag_check
            surface_pos = r_normalized * EARTH_RADIUS_M
            self.state[0] = surface_pos[0]
            self.state[1] = surface_pos[1]
            self.state[2] = surface_pos[2] - EARTH_RADIUS_M
            self.state[5] = 0.0

        # Step engine forward exactly once
        self.engine.propellant_mass = saved_prop
        self.engine.current_throttle = saved_thr
        self.engine.step(throttle, 101325.0 * np.exp(-max(0, spherical_alt)/8500.0), dt)

        ps["time"] += dt
        ps["pos_x"], ps["pos_y"], ps["pos_z"] = self.state[0:3]
        ps["vel_x"], ps["vel_y"], ps["vel_z"] = self.state[3:6]
        ps["accel_x"], ps["accel_y"], ps["accel_z"] = a1
        ps["gyro_x"],  ps["gyro_y"],  ps["gyro_z"]  = self.state[10:13]
        ps["fuel_mass"] = self.engine.propellant_mass
        ps["true_alt"] = spherical_alt
