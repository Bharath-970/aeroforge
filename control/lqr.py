"""
LQR (Linear Quadratic Regulator) for rocket landing.

Linearizes the rocket dynamics around the hover equilibrium point
(altitude h, velocity = 0, attitude = vertical).

State vector (linearized, 6 elements):
    dz    — altitude error (m)
    dvz   — vertical velocity error (m/s)
    dx    — horizontal position error x (m)
    dvx   — horizontal velocity error x (m/s)
    dy    — horizontal position error y (m)
    dvy   — horizontal velocity error y (m/s)

Control vector (3 elements):
    u1 — throttle delta (fraction, around hover throttle)
    u2 — gimbal pitch (rad)
    u3 — gimbal yaw (rad)

LQR minimizes:
    J = ∫ (x'Qx + u'Ru) dt

Q penalizes state error, R penalizes control effort.
Solve DARE (Discrete Algebraic Riccati Equation) offline.

Why LQR over PID:
  - Optimally balances state regulation vs control effort
  - Handles coupling between axes (PID treats them independently)
  - Stability guaranteed for the linearized system
  - Single gain matrix K — easier to certify than 6 PID tunings
"""

import numpy as np
from scipy.linalg import solve_discrete_are, solve_continuous_are
from config.constants import G0, ROCKET_DRY_MASS, ROCKET_FUEL_MASS, ROCKET_MAX_THRUST


def compute_hover_throttle(mass: float, max_thrust: float) -> float:
    """Throttle required to hover (thrust = weight)."""
    return (mass * G0) / max_thrust


def build_linearized_system(mass: float, max_thrust: float, dt: float):
    """
    Build linearized A, B matrices for hover trim.

    Continuous-time plant:
        ddz  = (T/m)*u1 - g         (vertical)
        ddx  = (T/m)*u2 * g/Isp ... simplified: ddx = g*u2  (small angle)
        ddy  = (T/m)*u3 * g  ...  simplified: ddy = g*u3

    After linearization about hover (u0 = mg/T):
        dz_dot  = dvz
        dvz_dot = (max_thrust/mass)*du1
        dx_dot  = dvx
        dvx_dot = G0 * du2          (gimbal creates horizontal force)
        dy_dot  = dvy
        dvy_dot = G0 * du3
    """
    T_m = max_thrust / mass  # T/m ratio

    # Continuous A (6x6)
    Ac = np.zeros((6, 6))
    Ac[0, 1] = 1.0   # dz_dot  = dvz
    Ac[2, 3] = 1.0   # dx_dot  = dvx
    Ac[4, 5] = 1.0   # dy_dot  = dvy

    # Continuous B (6x3)
    Bc = np.zeros((6, 3))
    Bc[1, 0] = T_m   # dvz from throttle
    Bc[3, 1] = G0    # dvx from gimbal pitch
    Bc[5, 2] = G0    # dvy from gimbal yaw

    # Discretize (Zero-Order Hold)
    I = np.eye(6)
    Ad = I + Ac * dt + 0.5 * (Ac @ Ac) * dt**2
    Bd = Bc * dt

    return Ac, Bc, Ad, Bd


def solve_lqr_gain(Ad: np.ndarray, Bd: np.ndarray,
                   Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Solve DARE and return LQR gain matrix K.
    u = -K @ x
    """
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)
    return K


class LQRLandingController:
    """
    LQR controller for rocket landing.
    Gain is recomputed when fuel mass changes significantly
    (because mass affects the linearization).
    """

    # State cost (penalize position and velocity errors)
    Q_DIAG = [
        10.0,  # dz    (altitude error matters most)
        5.0,   # dvz
        2.0,   # dx
        1.0,   # dvx
        2.0,   # dy
        1.0,   # dvy
    ]

    # Control cost (penalize aggressive commands)
    R_DIAG = [
        1.0,   # throttle delta
        5.0,   # gimbal pitch (structural stress)
        5.0,   # gimbal yaw
    ]

    MASS_RECOMPUTE_THRESHOLD = 50.0  # kg — recompute gain if mass changes by this much

    def __init__(self,
                 dry_mass: float = ROCKET_DRY_MASS,
                 max_thrust: float = ROCKET_MAX_THRUST,
                 dt: float = 0.05):
        self.dry_mass   = dry_mass
        self.max_thrust = max_thrust
        self.dt         = dt

        self.Q = np.diag(self.Q_DIAG)
        self.R = np.diag(self.R_DIAG)

        self._last_mass = dry_mass + ROCKET_FUEL_MASS
        self._K = None
        self._hover_throttle = 0.0

        self._recompute_gain(self._last_mass)

    def _recompute_gain(self, mass: float):
        _, _, Ad, Bd = build_linearized_system(mass, self.max_thrust, self.dt)
        self._K = solve_lqr_gain(Ad, Bd, self.Q, self.R)
        self._hover_throttle = compute_hover_throttle(mass, self.max_thrust)
        self._last_mass = mass

    def compute(self, state: dict, target_pos: np.ndarray,
                current_mass: float, dt: float) -> dict:
        """
        state keys: pos (3,), vel (3,)
        target_pos: (3,) desired landing position
        """
        # Recompute gain if mass has changed significantly
        if abs(current_mass - self._last_mass) > self.MASS_RECOMPUTE_THRESHOLD:
            self._recompute_gain(current_mass)

        pos = state["pos"]
        vel = state["vel"]

        # Error state (6-vector)
        x_err = np.array([
            pos[2] - target_pos[2],   # dz
            vel[2],                    # dvz (target = 0)
            pos[0] - target_pos[0],   # dx
            vel[0],                    # dvx
            pos[1] - target_pos[1],   # dy
            vel[1],                    # dvy
        ])

        # Control: u = -K @ x_err  → perturbation around trim
        u = -self._K @ x_err

        # Add hover trim throttle
        throttle = np.clip(self._hover_throttle + u[0], 0.0, 1.0)
        gimbal_pitch = np.clip(u[1], -np.radians(15), np.radians(15))
        gimbal_yaw   = np.clip(u[2], -np.radians(15), np.radians(15))

        return {
            "throttle": float(throttle),
            "gimbal_pitch": float(gimbal_pitch),
            "gimbal_yaw": float(gimbal_yaw),
            "grid_fin_roll": 0.0,
            "x_error": x_err,
            "u_raw": u,
        }

    @property
    def gain_matrix(self) -> np.ndarray:
        return self._K.copy()

    @property
    def hover_throttle(self) -> float:
        return self._hover_throttle
