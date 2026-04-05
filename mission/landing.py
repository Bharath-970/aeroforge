"""
Rocket landing flight director.

Runs the real-time control loop:
  1. Read sensors (via HAL)
  2. Fuse into state estimate (EKF)
  3. Run control law (LQR or PID)
  4. Send actuator commands (via HAL)
  5. Log telemetry

Flight phases:
  POWERED_DESCENT → TERMINAL_APPROACH → TOUCHDOWN
"""

import numpy as np
import time
from enum import Enum, auto
from dataclasses import dataclass, field

from hal.base import HAL, ActuatorCommand
from estimation.kalman import RocketEKF
from control.lqr import LQRLandingController
from control.pid import LandingPIDController
from config.constants import CONTROL_DT, LANDING_MAX_VELOCITY, LANDING_MAX_TILT


class FlightPhase(Enum):
    POWERED_DESCENT  = auto()   # main burn, high altitude
    TERMINAL_APPROACH= auto()   # below 500m, precision landing
    TOUCHDOWN        = auto()   # landed
    ABORT            = auto()   # fault detected


@dataclass
class LandingTelemetry:
    time: float
    phase: str
    altitude: float
    velocity_z: float
    velocity_x: float
    velocity_y: float
    throttle: float
    gimbal_pitch: float
    gimbal_yaw: float
    fuel_mass: float
    ekf_pos_uncertainty: float
    controller: str


class LandingDirector:
    """
    Autonomous landing flight director.

    controller_type: "lqr" (recommended) or "pid"
    """

    POWERED_DESCENT_ALT  = 500.0   # m — switch to terminal at this altitude
    TERMINAL_ALT         = 20.0    # m — very slow final descent
    TOUCHDOWN_VEL_LIMIT  = LANDING_MAX_VELOCITY  # m/s

    def __init__(self,
                 hal: HAL,
                 target_landing_pos: np.ndarray = None,
                 controller_type: str = "lqr",
                 dt: float = CONTROL_DT,
                 telemetry_callback=None):

        self.hal = hal
        self.target_pos = target_landing_pos if target_landing_pos is not None \
                          else np.zeros(3)
        self.dt = dt
        self.telemetry_callback = telemetry_callback

        # State estimator
        self.ekf = RocketEKF()

        # Controllers
        self.lqr = LQRLandingController(dt=dt)
        self.pid = LandingPIDController()
        self.controller_type = controller_type

        self.phase = FlightPhase.POWERED_DESCENT
        self.telemetry: list[LandingTelemetry] = []
        self._t = 0.0

    def run(self, max_duration_s: float = 300.0) -> bool:
        """
        Run the landing control loop.
        Returns True if landed successfully.

        In real hardware this runs as a fixed-rate ISR or RTOS task.
        In sim, call this method to execute the full landing sequence.
        """
        self.hal.actuators.arm()

        # Initialize EKF with first GPS fix
        gps  = self.hal.sensors.read_gps()
        baro = self.hal.sensors.read_baro()
        from physics.orbit import keplerian_to_eci  # avoid circular
        from config.constants import EARTH_RADIUS_M
        R = EARTH_RADIUS_M
        lat_rad = np.radians(gps.latitude)
        lon_rad = np.radians(gps.longitude)
        pos_enu = np.array([
            R * (lon_rad - np.radians(-80.649)) * np.cos(lat_rad),
            R * (lat_rad - np.radians(28.573)),
            gps.altitude,
        ])
        vel_enu = np.array([gps.vel_east, gps.vel_north, -gps.vel_down])
        self.ekf.initialize(pos_enu, vel_enu)

        t_start = time.monotonic() if hasattr(self.hal.sensors, 'mav') else 0.0
        n_steps = int(max_duration_s / self.dt)

        for step in range(n_steps):
            t_loop_start = time.monotonic()

            # 1. Read sensors
            imu  = self.hal.sensors.read_imu()
            baro = self.hal.sensors.read_baro()
            fuel = self.hal.sensors.read_fuel_mass()

            # Read GPS at 5 Hz (every 4th iteration at 20 Hz control loop)
            gps = None
            if step % 4 == 0:
                gps = self.hal.sensors.read_gps()

            # 2. EKF update
            self.ekf.predict(imu, self.dt)
            self.ekf.update_baro(baro)
            if gps is not None:
                self.ekf.update_gps(gps)

            # 3. Extract state estimates
            pos = self.ekf.position
            vel = self.ekf.velocity
            alt = self.ekf.altitude

            # 4. Phase transitions
            if alt < self.POWERED_DESCENT_ALT and self.phase == FlightPhase.POWERED_DESCENT:
                self.phase = FlightPhase.TERMINAL_APPROACH

            if alt < 0.5 and abs(vel[2]) < 1.5:
                self.phase = FlightPhase.TOUCHDOWN

            # 5. Abort checks
            if self._check_abort(pos, vel, fuel):
                self.phase = FlightPhase.ABORT
                self.hal.actuators.disarm()
                return False

            if self.phase == FlightPhase.TOUCHDOWN:
                break

            # 6. Compute control output
            total_mass = self.lqr.dry_mass + fuel
            state_dict = {"pos": pos, "vel": vel}

            if self.controller_type == "lqr":
                cmd_dict = self.lqr.compute(state_dict, self.target_pos, total_mass, self.dt)
            else:
                # Build attitude for PID from EKF (simplified: assume small angles)
                cmd_dict = self.pid.compute(state_dict, self.target_pos, self.dt)

            # 7. Send command
            cmd = ActuatorCommand(
                throttle=cmd_dict["throttle"],
                gimbal_pitch=cmd_dict["gimbal_pitch"],
                gimbal_yaw=cmd_dict["gimbal_yaw"],
                grid_fin_roll=cmd_dict["grid_fin_roll"],
            )
            self.hal.actuators.send_command(cmd, dt=self.dt)

            # 8. Log telemetry
            telem = LandingTelemetry(
                time=self._t,
                phase=self.phase.name,
                altitude=alt,
                velocity_z=vel[2],
                velocity_x=vel[0],
                velocity_y=vel[1],
                throttle=cmd.throttle,
                gimbal_pitch=cmd.gimbal_pitch,
                gimbal_yaw=cmd.gimbal_yaw,
                fuel_mass=fuel,
                ekf_pos_uncertainty=float(np.mean(self.ekf.position_uncertainty)),
                controller=self.controller_type.upper(),
            )
            self.telemetry.append(telem)

            if self.telemetry_callback:
                self.telemetry_callback(telem)

            self._t += self.dt

            # Real-time pacing (only matters on actual hardware)
            elapsed = time.monotonic() - t_loop_start
            if elapsed < self.dt:
                time.sleep(self.dt - elapsed)

        success = self.phase == FlightPhase.TOUCHDOWN
        if success:
            cmd = ActuatorCommand(throttle=0, gimbal_pitch=0, gimbal_yaw=0, grid_fin_roll=0)
            self.hal.actuators.send_command(cmd)
        self.hal.actuators.disarm()
        return success

    def _check_abort(self, pos, vel, fuel) -> bool:
        """Abort if fuel critical and still falling fast."""
        if fuel < 5.0 and vel[2] < -5.0 and pos[2] > 50.0:
            return True
        return False
