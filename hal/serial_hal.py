"""
Serial / MAVLink HAL — real hardware backend.

Drop-in replacement for SimHAL. Connect a flight controller
(Pixhawk, Cube Orange, custom STM32) via USB/UART and this
module handles the protocol translation.

Requires: pymavlink  (pip install pymavlink)
Usage:
    from hal.serial_hal import SerialSensors, SerialActuators
    sensors   = SerialSensors(port="/dev/ttyUSB0", baud=57600)
    actuators = SerialActuators(mav=sensors.mav)
    hal = HAL(sensors, actuators)
"""

import time
import numpy as np
from hal.base import (
    SensorInterface, ActuatorInterface, ActuatorCommand,
    IMUReading, GPSReading, BaroReading
)


class SerialSensors(SensorInterface):
    """
    Reads sensor data from a MAVLink-speaking flight controller.
    Blocks until the requested message arrives (with timeout).
    """

    def __init__(self, port: str, baud: int = 57600, timeout: float = 1.0):
        try:
            from pymavlink import mavutil
        except ImportError:
            raise ImportError("pip install pymavlink  to use real hardware HAL")

        self.mav = mavutil.mavlink_connection(port, baud=baud)
        self.mav.wait_heartbeat(timeout=timeout)
        self._timeout = timeout
        self._fuel_mass = 0.0  # must be set externally from load-cell or flow meter

    def _recv(self, msg_type: str):
        return self.mav.recv_match(type=msg_type, blocking=True, timeout=self._timeout)

    def read_imu(self) -> IMUReading:
        msg = self._recv("RAW_IMU")
        if msg is None:
            raise TimeoutError("No RAW_IMU message received")
        # RAW_IMU values are in milli-g and milli-rad/s
        return IMUReading(
            accel_x=msg.xacc * 9.80665e-3,
            accel_y=msg.yacc * 9.80665e-3,
            accel_z=msg.zacc * 9.80665e-3,
            gyro_x=msg.xgyro * 1e-3,
            gyro_y=msg.ygyro * 1e-3,
            gyro_z=msg.zgyro * 1e-3,
            timestamp=time.monotonic(),
        )

    def read_gps(self) -> GPSReading:
        msg = self._recv("GPS_RAW_INT")
        if msg is None:
            raise TimeoutError("No GPS_RAW_INT message received")
        return GPSReading(
            latitude=msg.lat * 1e-7,
            longitude=msg.lon * 1e-7,
            altitude=msg.alt * 1e-3,        # mm → m
            vel_north=0.0,                   # need GPS_INPUT for NED vel
            vel_east=0.0,
            vel_down=0.0,
            hdop=msg.eph * 1e-2,
            timestamp=time.monotonic(),
        )

    def read_baro(self) -> BaroReading:
        msg = self._recv("SCALED_PRESSURE")
        if msg is None:
            raise TimeoutError("No SCALED_PRESSURE message received")
        pressure = msg.press_abs * 100.0     # hPa → Pa
        temp_k   = (msg.temperature / 100.0) + 273.15
        # ISA altitude inversion
        T0, P0, L = 288.15, 101325.0, 0.0065
        altitude = (T0 / L) * (1.0 - (pressure / P0) ** (287.05 * L / 9.80665))
        return BaroReading(
            pressure=pressure,
            temperature=temp_k,
            altitude=altitude,
            timestamp=time.monotonic(),
        )

    def read_fuel_mass(self) -> float:
        # Hook up to a load-cell amplifier publishing NAMED_VALUE_FLOAT("FUEL_KG")
        msg = self.mav.recv_match(type="NAMED_VALUE_FLOAT", blocking=False)
        if msg and msg.name.decode().strip("\x00") == "FUEL_KG":
            self._fuel_mass = msg.value
        return self._fuel_mass


class SerialActuators(ActuatorInterface):
    """
    Sends MAVLink commands to a flight controller.
    Uses RC_CHANNELS_OVERRIDE for throttle + gimbal channels.
    """

    # MAVLink RC channel mapping (adjust to your wiring)
    THROTTLE_CHANNEL = 3
    GIMBAL_PITCH_CHANNEL = 6
    GIMBAL_YAW_CHANNEL = 7

    def __init__(self, mav):
        self.mav = mav
        self._armed = False

    def arm(self) -> None:
        from pymavlink.dialects.v20 import common as mavlink2
        self.mav.mav.command_long_send(
            self.mav.target_system, self.mav.target_component,
            mavlink2.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 1, 0, 0, 0, 0, 0, 0,
        )
        self._armed = True

    def disarm(self) -> None:
        from pymavlink.dialects.v20 import common as mavlink2
        self.mav.mav.command_long_send(
            self.mav.target_system, self.mav.target_component,
            mavlink2.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        self._armed = False

    def send_command(self, cmd: ActuatorCommand, dt: float = 0.05) -> None:
        if not self._armed:
            return
        # Map 0–1 throttle → PWM 1000–2000 µs
        throttle_pwm    = int(1000 + cmd.throttle * 1000)
        # Map ±15° gimbal → PWM 1000–2000 µs
        pitch_pwm = int(1500 + cmd.gimbal_pitch / np.radians(15) * 500)
        yaw_pwm   = int(1500 + cmd.gimbal_yaw   / np.radians(15) * 500)

        channels = [65535] * 18   # 65535 = do not change this channel
        channels[self.THROTTLE_CHANNEL - 1]     = throttle_pwm
        channels[self.GIMBAL_PITCH_CHANNEL - 1] = pitch_pwm
        channels[self.GIMBAL_YAW_CHANNEL - 1]   = yaw_pwm

        self.mav.mav.rc_channels_override_send(
            self.mav.target_system,
            self.mav.target_component,
            *channels[:18],
        )
