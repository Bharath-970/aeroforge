"""
Hardware Abstraction Layer — abstract interfaces.

The control and estimation code ONLY talks to these interfaces.
Swap SimHAL for SerialHAL (or MAVLinkHAL) to run on real hardware
without touching a single line of control logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class IMUReading:
    """Raw IMU output — what a real IMU gives you."""
    accel_x: float   # m/s^2
    accel_y: float   # m/s^2
    accel_z: float   # m/s^2
    gyro_x: float    # rad/s
    gyro_y: float    # rad/s
    gyro_z: float    # rad/s
    timestamp: float # s


@dataclass
class GPSReading:
    """Raw GPS output."""
    latitude: float    # degrees
    longitude: float   # degrees
    altitude: float    # m (MSL)
    vel_north: float   # m/s
    vel_east: float    # m/s
    vel_down: float    # m/s
    hdop: float        # horizontal dilution of precision
    timestamp: float


@dataclass
class BaroReading:
    """Barometric pressure sensor."""
    pressure: float    # Pa
    temperature: float # K
    altitude: float    # m (computed from pressure)
    timestamp: float


@dataclass
class ActuatorCommand:
    """Command sent to actuators."""
    throttle: float       # 0.0 – 1.0 (fraction of max thrust)
    gimbal_pitch: float   # rad (thrust vector control, pitch axis)
    gimbal_yaw: float     # rad (thrust vector control, yaw axis)
    grid_fin_roll: float  # rad (roll control via grid fins)


class SensorInterface(ABC):
    """Abstract sensor suite. Implement for sim or real hardware."""

    @abstractmethod
    def read_imu(self) -> IMUReading:
        ...

    @abstractmethod
    def read_gps(self) -> GPSReading:
        ...

    @abstractmethod
    def read_baro(self) -> BaroReading:
        ...

    @abstractmethod
    def read_fuel_mass(self) -> float:
        """Return current fuel mass in kg."""
        ...


class ActuatorInterface(ABC):
    """Abstract actuator suite."""

    @abstractmethod
    def send_command(self, cmd: ActuatorCommand) -> None:
        ...

    @abstractmethod
    def arm(self) -> None:
        ...

    @abstractmethod
    def disarm(self) -> None:
        ...


class HAL:
    """Combines sensors + actuators into a single interface."""

    def __init__(self, sensors: SensorInterface, actuators: ActuatorInterface):
        self.sensors = sensors
        self.actuators = actuators
