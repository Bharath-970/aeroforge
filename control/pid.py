"""
PID controller — baseline for rocket landing.

Three cascaded PIDs:
  1. Altitude PID   → target vertical velocity
  2. Velocity PID   → target throttle
  3. Attitude PID   → target gimbal angles (stabilize tilt)

Anti-windup on all integrators (clamp + back-calculation).
"""

import numpy as np


class PID:
    """Single-axis PID with anti-windup."""

    def __init__(self, kp: float, ki: float, kd: float,
                 output_min: float = -np.inf,
                 output_max: float =  np.inf,
                 integral_limit: float = 1e6):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        self.integral_limit = integral_limit

        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = None

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = None

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        error = setpoint - measurement

        # Proportional
        p = self.kp * error

        # Integral with clamping anti-windup
        self._integral += error * dt
        self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)
        i = self.ki * self._integral

        # Derivative (on measurement to avoid derivative kick on setpoint change)
        d = self.kd * (error - self._prev_error) / dt if dt > 1e-6 else 0.0
        self._prev_error = error

        output = p + i + d

        # Back-calculation anti-windup: unwind integral if saturated
        output_clamped = np.clip(output, self.output_min, self.output_max)
        if output != output_clamped:
            self._integral -= (output - output_clamped) / (self.ki + 1e-12)

        return output_clamped


class LandingPIDController:
    """
    Cascaded PID for autonomous rocket landing.

    Outer loop:  altitude error → vertical velocity target
    Middle loop: velocity error → throttle command
    Inner loop:  attitude error → gimbal commands
    """

    def __init__(self):
        # Altitude → velocity setpoint
        self.alt_pid = PID(kp=0.5, ki=0.0, kd=0.2,
                           output_min=-20.0, output_max=0.0)  # target v_z (m/s, negative = descending)

        # Vertical velocity → throttle
        self.vel_pid = PID(kp=0.08, ki=0.02, kd=0.05,
                           output_min=0.0, output_max=1.0)

        # Attitude (pitch/roll) → gimbal
        self.pitch_pid = PID(kp=2.0, ki=0.1, kd=0.5,
                             output_min=-np.radians(15), output_max=np.radians(15))
        self.yaw_pid   = PID(kp=2.0, ki=0.1, kd=0.5,
                             output_min=-np.radians(15), output_max=np.radians(15))

        # Horizontal position → horizontal velocity target
        self.pos_x_pid = PID(kp=0.3, ki=0.0, kd=0.1,
                             output_min=-5.0, output_max=5.0)
        self.pos_y_pid = PID(kp=0.3, ki=0.0, kd=0.1,
                             output_min=-5.0, output_max=5.0)

    def compute(self, state: dict, target_pos: np.ndarray, dt: float) -> dict:
        """
        state keys: pos, vel, attitude_deg (pitch, yaw, roll)
        Returns: throttle, gimbal_pitch, gimbal_yaw
        """
        pos = state["pos"]
        vel = state["vel"]
        alt = pos[2]
        v_z = vel[2]
        pitch_deg = state.get("pitch_deg", 0.0)
        yaw_deg   = state.get("yaw_deg", 0.0)

        # Outer loop: altitude → target vertical velocity
        # Approach profile: slow down proportionally to altitude
        approach_v = -np.clip(alt * 0.5, 0.5, 20.0)  # m/s (always negative)
        target_vz = self.alt_pid.update(approach_v, v_z, dt)

        # Middle loop: velocity error → throttle
        throttle = self.vel_pid.update(target_vz, v_z, dt)

        # Horizontal position correction via gimbal
        target_vx = self.pos_x_pid.update(target_pos[0], pos[0], dt)
        target_vy = self.pos_y_pid.update(target_pos[1], pos[1], dt)

        # Convert horizontal velocity error to attitude correction
        vx_error = target_vx - vel[0]
        vy_error = target_vy - vel[1]

        gimbal_pitch = self.pitch_pid.update(vy_error * 0.1, pitch_deg, dt)
        gimbal_yaw   = self.yaw_pid.update(vx_error * 0.1, yaw_deg, dt)

        return {
            "throttle": float(throttle),
            "gimbal_pitch": float(gimbal_pitch),
            "gimbal_yaw": float(gimbal_yaw),
            "grid_fin_roll": 0.0,
        }

    def reset(self):
        for pid in [self.alt_pid, self.vel_pid,
                    self.pitch_pid, self.yaw_pid,
                    self.pos_x_pid, self.pos_y_pid]:
            pid.reset()
