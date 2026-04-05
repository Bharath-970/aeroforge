"""
Simulation HAL — feeds real sensor readings from the physics engine
with realistic noise characteristics matching actual hardware specs.

Noise models based on:
  - IMU: MPU-6000 (common flight controller IMU)
  - GPS: u-blox M9N
  - Baro: MS5611
"""

import numpy as np
from hal.base import (
    SensorInterface, ActuatorInterface, ActuatorCommand,
    IMUReading, GPSReading, BaroReading
)


class SimSensors(SensorInterface):
    """
    Wraps the physics state and injects sensor noise.
    physics_state is a dict updated by the rocket physics engine each step.
    """

    # Noise specs (1-sigma, based on real datasheet values)
    ACCEL_NOISE_STD = 0.05        # m/s^2  (MPU-6000)
    GYRO_NOISE_STD = 0.003        # rad/s
    GPS_POS_NOISE_STD = 2.5       # m      (u-blox M9N CEP ~1.5m → sigma ~2.5m)
    GPS_VEL_NOISE_STD = 0.1       # m/s
    BARO_ALTITUDE_NOISE_STD = 0.5 # m      (MS5611)
    BARO_TEMP_NOISE_STD = 0.5     # K

    def __init__(self, physics_state: dict, rng: np.random.Generator = None):
        self._state = physics_state
        self._rng = rng or np.random.default_rng(42)

    def _noise(self, std: float) -> float:
        return self._rng.normal(0.0, std)

    def read_imu(self) -> IMUReading:
        s = self._state
        return IMUReading(
            accel_x=s["accel_x"] + self._noise(self.ACCEL_NOISE_STD),
            accel_y=s["accel_y"] + self._noise(self.ACCEL_NOISE_STD),
            accel_z=s["accel_z"] + self._noise(self.ACCEL_NOISE_STD),
            gyro_x=s["gyro_x"]  + self._noise(self.GYRO_NOISE_STD),
            gyro_y=s["gyro_y"]  + self._noise(self.GYRO_NOISE_STD),
            gyro_z=s["gyro_z"]  + self._noise(self.GYRO_NOISE_STD),
            timestamp=s["time"],
        )

    def read_gps(self) -> GPSReading:
        s = self._state
        # Convert ENU position to lat/lon (linearized around launch site)
        lat0, lon0 = s.get("lat0", 28.5729), s.get("lon0", -80.6490)  # Cape Canaveral
        R_earth = 6_371_000.0
        lat = lat0 + np.degrees(s["pos_y"] / R_earth) + self._noise(self.GPS_POS_NOISE_STD / R_earth * 180 / np.pi)
        lon = lon0 + np.degrees(s["pos_x"] / (R_earth * np.cos(np.radians(lat0)))) + self._noise(self.GPS_POS_NOISE_STD / R_earth * 180 / np.pi)
        return GPSReading(
            latitude=lat,
            longitude=lon,
            altitude=s["pos_z"]      + self._noise(self.GPS_POS_NOISE_STD),
            vel_north=s["vel_y"]     + self._noise(self.GPS_VEL_NOISE_STD),
            vel_east=s["vel_x"]      + self._noise(self.GPS_VEL_NOISE_STD),
            vel_down=-s["vel_z"]     + self._noise(self.GPS_VEL_NOISE_STD),
            hdop=1.2,
            timestamp=s["time"],
        )

    def read_baro(self) -> BaroReading:
        s = self._state
        alt = s["pos_z"]
        # ISA pressure model
        T0, P0, L = 288.15, 101325.0, 0.0065
        T = T0 - L * alt
        pressure = P0 * (T / T0) ** (9.80665 / (287.05 * L))
        return BaroReading(
            pressure=pressure,
            temperature=T        + self._noise(self.BARO_TEMP_NOISE_STD),
            altitude=alt         + self._noise(self.BARO_ALTITUDE_NOISE_STD),
            timestamp=s["time"],
        )

    def read_fuel_mass(self) -> float:
        return self._state["fuel_mass"]


class SimActuators(ActuatorInterface):
    """
    Receives commands and writes them into physics_state
    for the physics engine to consume next tick.
    Enforces actuator limits (slew rate, saturation).
    """

    MAX_GIMBAL_RAD = np.radians(15.0)  # ±15° TVC range
    THROTTLE_SLEW = 0.5                # max throttle change per second

    def __init__(self, physics_state: dict):
        self._state = physics_state
        self._last_throttle = 0.0
        self._armed = False

    def arm(self) -> None:
        self._armed = True
        self._state["armed"] = True

    def disarm(self) -> None:
        self._armed = False
        self._state["armed"] = False
        self._state["cmd_throttle"] = 0.0

    def send_command(self, cmd: ActuatorCommand, dt: float = 0.05) -> None:
        if not self._armed:
            return

        # Throttle slew-rate limit
        max_delta = self.THROTTLE_SLEW * dt
        throttle = np.clip(cmd.throttle, 0.0, 1.0)
        throttle = np.clip(throttle, self._last_throttle - max_delta, self._last_throttle + max_delta)
        self._last_throttle = throttle

        self._state["cmd_throttle"]    = throttle
        self._state["cmd_gimbal_pitch"] = np.clip(cmd.gimbal_pitch, -self.MAX_GIMBAL_RAD, self.MAX_GIMBAL_RAD)
        self._state["cmd_gimbal_yaw"]   = np.clip(cmd.gimbal_yaw,   -self.MAX_GIMBAL_RAD, self.MAX_GIMBAL_RAD)
        self._state["cmd_grid_fin"]     = cmd.grid_fin_roll
