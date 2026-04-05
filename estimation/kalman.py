"""
Extended Kalman Filter for rocket state estimation.

State vector (9 elements):
    pos   [0:3]  — ENU position (m)
    vel   [3:6]  — ENU velocity (m/s)
    bias  [6:9]  — accelerometer bias (m/s^2) — slowly-varying sensor error

Measurements (fused):
    z_imu  — accelerometer (3)   → integrated to propagate state
    z_baro — barometric altitude (1)
    z_gps  — position + velocity (6)

This is the same filter architecture used in production autopilots
(ArduPilot EKF2, PX4 EKF2).
"""

import numpy as np
from hal.base import IMUReading, GPSReading, BaroReading


# ---- Noise covariances (tuned to real sensor specs) ---- #

# Process noise (Q)
Q_POS_STD   = 0.1    # m      position process noise
Q_VEL_STD   = 0.3    # m/s    velocity process noise
Q_BIAS_STD  = 1e-4   # m/s^2  accelerometer bias random walk

# Measurement noise (R)
R_BARO_STD  = 0.5    # m      barometric altitude
R_GPS_P_STD = 2.5    # m      GPS position
R_GPS_V_STD = 0.1    # m/s    GPS velocity


class RocketEKF:
    """
    EKF for rocket landing.
    Fuses IMU (propagation) + barometer + GPS (corrections).
    """

    def __init__(self, g: float = 9.80665):
        self.g = g
        n = 9
        self.x = np.zeros(n)         # state estimate
        self.P = np.eye(n) * 100.0   # covariance (large initial uncertainty)

        # Build fixed noise matrices
        q_diag = np.array([Q_POS_STD**2]*3 + [Q_VEL_STD**2]*3 + [Q_BIAS_STD**2]*3)
        self.Q = np.diag(q_diag)

        self.R_baro = np.array([[R_BARO_STD**2]])
        self.R_gps  = np.diag([R_GPS_P_STD**2]*3 + [R_GPS_V_STD**2]*3)

        self._initialized = False

    def initialize(self, pos: np.ndarray, vel: np.ndarray):
        self.x[0:3] = pos
        self.x[3:6] = vel
        self.x[6:9] = np.zeros(3)   # zero initial bias
        self._initialized = True

    # ------------------------------------------------------------------ #
    #  Prediction step (IMU integration)                                  #
    # ------------------------------------------------------------------ #

    def predict(self, imu: IMUReading, dt: float) -> None:
        if not self._initialized:
            return

        # Measured acceleration (bias-corrected)
        a_meas = np.array([imu.accel_x, imu.accel_y, imu.accel_z])
        a_corrected = a_meas - self.x[6:9]

        # Add gravity (ENU: gravity acts in -z direction)
        a_corrected[2] -= -self.g   # IMU measures specific force; remove gravity

        # State transition (constant acceleration kinematics)
        pos_new = self.x[0:3] + self.x[3:6] * dt + 0.5 * a_corrected * dt**2
        vel_new = self.x[3:6] + a_corrected * dt
        bias_new = self.x[6:9]   # bias random walk (modeled in Q)

        self.x[0:3] = pos_new
        self.x[3:6] = vel_new
        self.x[6:9] = bias_new

        # Jacobian F (linearized state transition)
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        F[0:3, 6:9] = -0.5 * np.eye(3) * dt**2
        F[3:6, 6:9] = -np.eye(3) * dt

        self.P = F @ self.P @ F.T + self.Q

    # ------------------------------------------------------------------ #
    #  Update steps (measurement corrections)                             #
    # ------------------------------------------------------------------ #

    def _update(self, z: np.ndarray, z_pred: np.ndarray,
                H: np.ndarray, R: np.ndarray) -> None:
        """Generic EKF measurement update."""
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        innovation = z - z_pred
        self.x = self.x + K @ innovation
        self.P = (np.eye(len(self.x)) - K @ H) @ self.P

    def update_baro(self, baro: BaroReading) -> None:
        if not self._initialized:
            return
            
        # Allow simulated sensor failures/dropouts
        if hasattr(baro, 'valid') and not baro.valid:
            return
            
        z = np.array([baro.altitude])
        z_pred = np.array([self.x[2]])           # predicted altitude
        H = np.zeros((1, 9))
        H[0, 2] = 1.0
        
        # Innovation gating (Chi-Square) to reject catastrophic pressure anomalies
        innovation = z - z_pred
        S = H @ self.P @ H.T + self.R_baro
        try:
            if (innovation**2 / S)[0,0] > 9.0: # ~3-sigma rejection
                return
        except Exception:
            pass
            
        self._update(z, z_pred, H, self.R_baro)

    def update_gps(self, gps: GPSReading) -> None:
        if not self._initialized:
            return
            
        # Handle GPS Dropouts (simulated lack of satellites)
        if hasattr(gps, 'valid') and not gps.valid:
            # Coasting on IMU
            return
            
        # Convert GPS lat/lon to ENU (linearized)
        lat0, lon0 = 28.5729, -80.6490
        R_earth = 6_371_000.0
        pos_x = np.radians(gps.longitude - lon0) * R_earth * np.cos(np.radians(lat0))
        pos_y = np.radians(gps.latitude  - lat0) * R_earth
        pos_z = gps.altitude

        z = np.array([pos_x, pos_y, pos_z,
                      gps.vel_east, gps.vel_north, -gps.vel_down])
        z_pred = np.concatenate([self.x[0:3], self.x[3:6]])

        H = np.zeros((6, 9))
        H[0:6, 0:6] = np.eye(6)

        # Innovation gating for multipath / spoofing rejection
        innovation = z - z_pred
        S = H @ self.P @ H.T + self.R_gps
        try:
            S_inv = np.linalg.inv(S)
            mahalanobis_sq = innovation.T @ S_inv @ innovation
            if mahalanobis_sq > 25.0: # high confidence rejection threshold
                return # Reject severe multipath spike
        except np.linalg.LinAlgError:
            pass

        self._update(z, z_pred, H, self.R_gps)

    # ------------------------------------------------------------------ #
    #  State access                                                        #
    # ------------------------------------------------------------------ #

    @property
    def position(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6].copy()

    @property
    def altitude(self) -> float:
        return float(self.x[2])

    @property
    def vertical_velocity(self) -> float:
        return float(self.x[5])

    @property
    def accel_bias(self) -> np.ndarray:
        return self.x[6:9].copy()

    @property
    def position_uncertainty(self) -> np.ndarray:
        """1-sigma position uncertainty (m)."""
        return np.sqrt(np.diag(self.P)[0:3])
