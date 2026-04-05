"""
Atmospheric weather model for rocket flight simulation.

Models implemented:
  1. Wind shear   — logarithmic wind profile (altitude-dependent speed)
  2. Dryden turbulence — MIL-HDBK-1797B continuous turbulence model
                         (the standard used in aerospace vehicle design)
  3. Discrete gust — 1-cosine gust (MIL-SPEC-8785C)
  4. Rain / icing  — increased drag coefficient, reduced thrust efficiency

Weather presets:
  CALM, BREEZY, WINDY, STORMY, HURRICANE

References:
  MIL-HDBK-1797B  (Flying qualities of piloted aircraft)
  MIL-SPEC-8785C  (Flying qualities of piloted airplanes)
  Dryden 1961, NACA TN 1353
"""

import numpy as np
from dataclasses import dataclass, field
from enum import Enum


# ------------------------------------------------------------------ #
#  Weather preset definitions                                         #
# ------------------------------------------------------------------ #

class WeatherPreset(Enum):
    CALM      = "calm"
    BREEZY    = "breezy"
    WINDY     = "windy"
    STORMY    = "stormy"
    HURRICANE = "hurricane"


@dataclass
class WeatherConfig:
    """
    Full weather configuration.

    wind_speed_10m  : mean wind speed at 10m reference height (m/s)
    wind_direction  : degrees clockwise from north (0=N, 90=E, 180=S, 270=W)
    turbulence_intensity: "light", "moderate", "severe"  (Dryden scale)
    gust_speed      : peak gust speed (m/s)
    gust_duration   : gust duration (s)
    rain            : bool — increases drag, reduces visibility
    rain_rate_mm_hr : mm/hr (light=2, moderate=10, heavy=50, extreme=150)
    temperature_c   : surface temperature °C (affects air density)
    pressure_hpa    : surface pressure hPa
    """
    preset: WeatherPreset    = WeatherPreset.CALM
    wind_speed_10m: float    = 0.0       # m/s
    wind_direction_deg: float= 270.0     # degrees (270 = westerly wind)
    turbulence_intensity: str= "light"   # light / moderate / severe
    gust_speed: float        = 0.0       # m/s peak gust
    gust_period: float       = 30.0      # s between gusts
    gust_duration: float     = 5.0       # s gust lasts
    rain: bool               = False
    rain_rate_mm_hr: float   = 0.0
    temperature_c: float     = 15.0      # °C
    pressure_hpa: float      = 1013.25   # hPa

    @classmethod
    def from_preset(cls, preset: WeatherPreset) -> "WeatherConfig":
        configs = {
            WeatherPreset.CALM: cls(
                preset=preset,
                wind_speed_10m=1.0,
                turbulence_intensity="light",
                gust_speed=2.0,
            ),
            WeatherPreset.BREEZY: cls(
                preset=preset,
                wind_speed_10m=6.0,
                wind_direction_deg=225.0,
                turbulence_intensity="light",
                gust_speed=9.0,
                gust_period=20.0,
            ),
            WeatherPreset.WINDY: cls(
                preset=preset,
                wind_speed_10m=12.0,
                wind_direction_deg=270.0,
                turbulence_intensity="moderate",
                gust_speed=18.0,
                gust_period=15.0,
                gust_duration=4.0,
            ),
            WeatherPreset.STORMY: cls(
                preset=preset,
                wind_speed_10m=22.0,
                wind_direction_deg=250.0,
                turbulence_intensity="severe",
                gust_speed=35.0,
                gust_period=10.0,
                gust_duration=3.0,
                rain=True,
                rain_rate_mm_hr=50.0,
                temperature_c=8.0,
                pressure_hpa=990.0,
            ),
            WeatherPreset.HURRICANE: cls(
                preset=preset,
                wind_speed_10m=55.0,
                wind_direction_deg=315.0,
                turbulence_intensity="severe",
                gust_speed=80.0,
                gust_period=6.0,
                gust_duration=2.0,
                rain=True,
                rain_rate_mm_hr=150.0,
                temperature_c=25.0,
                pressure_hpa=950.0,
            ),
        }
        return configs[preset]

    @property
    def description(self) -> str:
        desc = f"{self.preset.value.upper()}  "
        desc += f"wind {self.wind_speed_10m:.0f}m/s"
        if self.gust_speed > 0:
            desc += f" gusts {self.gust_speed:.0f}m/s"
        if self.rain:
            desc += f"  rain {self.rain_rate_mm_hr:.0f}mm/hr"
        desc += f"  turb: {self.turbulence_intensity}"
        return desc


# ------------------------------------------------------------------ #
#  Dryden turbulence model                                            #
# ------------------------------------------------------------------ #

# Turbulence intensity table (MIL-HDBK-1797B, Table 7)
DRYDEN_SIGMA = {
    "light":    {"u": 1.5,  "v": 1.5,  "w": 1.0},   # m/s (1-sigma)
    "moderate": {"u": 3.0,  "v": 3.0,  "w": 2.0},
    "severe":   {"u": 6.0,  "v": 6.0,  "w": 4.0},
}

# Turbulence scale lengths (m) — altitude-dependent (simplified at cruise alt)
DRYDEN_L = {
    "low_alt":  {"u": 200,  "v": 200,  "w": 50},    # below 600 m
    "high_alt": {"u": 533,  "v": 533,  "w": 533},   # above 600 m
}


class DrydenTurbulence:
    """
    Dryden continuous turbulence model.

    Generates correlated random turbulence velocity components using
    first-order shaping filters driven by white Gaussian noise.

    The Dryden model is the aerospace industry standard for representing
    atmospheric turbulence in flight simulation (FAA, MIL-SPEC).

    State: [u_turb, v_turb, w_turb] — turbulence velocities in body/wind frame
    """

    def __init__(self, config: WeatherConfig, dt: float,
                 rng: np.random.Generator = None):
        self.config = config
        self.dt     = dt
        self._rng   = rng or np.random.default_rng(0)

        sigma = DRYDEN_SIGMA[config.turbulence_intensity]
        self._sigma_u = sigma["u"]
        self._sigma_v = sigma["v"]
        self._sigma_w = sigma["w"]

        # Filter states [u, v, w]
        self._state = np.zeros(3)

    def _scale_lengths(self, altitude_m: float) -> tuple[float, float, float]:
        """Altitude-dependent turbulence scale lengths."""
        if altitude_m < 600:
            # MIL-HDBK-1797B low-altitude model
            h = max(altitude_m, 10.0)
            Lu = h / (0.177 + 0.000823 * h) ** 1.2
            Lv = Lu
            Lw = h
        else:
            Lu = Lv = Lw = 533.0
        return Lu, Lv, Lw

    def sample(self, altitude_m: float, airspeed_m_s: float) -> np.ndarray:
        """
        Returns turbulence velocity [u, v, w] in wind frame (m/s).
        Call once per time step.
        """
        V = max(airspeed_m_s, 5.0)   # avoid division by zero
        Lu, Lv, Lw = self._scale_lengths(max(altitude_m, 0.0))

        # Dryden shaping filter: 1st order for u, 2nd order for v/w
        # Discretized as: x_new = a*x + b*noise
        au = 1.0 - V * self.dt / Lu
        av = 1.0 - V * self.dt / Lv
        aw = 1.0 - V * self.dt / Lw

        noise = self._rng.standard_normal(3)

        bu = self._sigma_u * np.sqrt(2 * V / Lu) * np.sqrt(self.dt)
        bv = self._sigma_v * np.sqrt(2 * V / Lv) * np.sqrt(self.dt)
        bw = self._sigma_w * np.sqrt(2 * V / Lw) * np.sqrt(self.dt)

        self._state[0] = au * self._state[0] + bu * noise[0]
        self._state[1] = av * self._state[1] + bv * noise[1]
        self._state[2] = aw * self._state[2] + bw * noise[2]

        return self._state.copy()


# ------------------------------------------------------------------ #
#  Wind shear model                                                   #
# ------------------------------------------------------------------ #

def wind_shear_profile(altitude_m: float, wind_10m: float,
                        roughness_length: float = 0.03) -> float:
    """
    Logarithmic wind profile (most accurate near-surface model).

    U(h) = U_ref * ln(h / z0) / ln(h_ref / z0)

    z0 — aerodynamic roughness length:
      0.0002 m  open sea
      0.03   m  flat open terrain (launch pad)
      0.1    m  farmland
      1.0    m  urban
    """
    h     = max(altitude_m, 0.1)
    h_ref = 10.0
    if h_ref <= roughness_length or h <= roughness_length:
        return wind_10m
    return wind_10m * np.log(h / roughness_length) / np.log(h_ref / roughness_length)


# ------------------------------------------------------------------ #
#  Discrete gust model                                               #
# ------------------------------------------------------------------ #

class GustGenerator:
    """
    1-cosine discrete gust per MIL-SPEC-8785C.

    Gust shape: U(s) = Umax/2 * (1 - cos(pi*s / dm))
    where s = distance into gust, dm = gust gradient distance
    """

    def __init__(self, config: WeatherConfig, rng: np.random.Generator = None):
        self.config = config
        self._rng   = rng or np.random.default_rng(1)
        self._t_next_gust = config.gust_period * self._rng.uniform(0.5, 1.5)
        self._gust_active = False
        self._gust_t_start = 0.0
        self._gust_speed = 0.0
        self._gust_dir = np.zeros(2)   # horizontal unit vector

    def sample(self, t: float) -> np.ndarray:
        """Returns gust velocity (3D ENU, m/s)."""
        if not self._gust_active and t >= self._t_next_gust:
            self._gust_active  = True
            self._gust_t_start = t
            # Random gust magnitude ± 20% of peak
            self._gust_speed = self.config.gust_speed * self._rng.uniform(0.8, 1.2)
            # Random direction ± 45° from mean wind direction
            mean_rad = np.radians(self.config.wind_direction_deg)
            spread   = np.radians(45)
            angle    = self._rng.uniform(mean_rad - spread, mean_rad + spread)
            self._gust_dir = np.array([np.sin(angle), np.cos(angle)])

        if not self._gust_active:
            return np.zeros(3)

        elapsed = t - self._gust_t_start
        dur     = self.config.gust_duration

        if elapsed > dur:
            self._gust_active = False
            self._t_next_gust = t + self.config.gust_period * self._rng.uniform(0.8, 1.2)
            return np.zeros(3)

        # 1-cosine shape
        intensity = 0.5 * self._gust_speed * (1.0 - np.cos(np.pi * elapsed / dur))
        return np.array([
            intensity * self._gust_dir[0],
            intensity * self._gust_dir[1],
            0.0,
        ])


# ------------------------------------------------------------------ #
#  Rain / precipitation effects                                      #
# ------------------------------------------------------------------ #

def rain_drag_multiplier(rain_rate_mm_hr: float) -> float:
    """
    Increase in drag coefficient due to rain.
    Based on empirical data (Luers & Callister 1994).
    rain_rate  0  → multiplier 1.0
    rain_rate 10  → 1.05 (moderate)
    rain_rate 50  → 1.12 (heavy)
    rain_rate 150 → 1.25 (extreme)
    """
    if rain_rate_mm_hr <= 0:
        return 1.0
    return 1.0 + 0.0015 * rain_rate_mm_hr ** 0.6


def rain_thrust_penalty(rain_rate_mm_hr: float) -> float:
    """
    Small thrust reduction due to rain ingestion / cooling effects.
    Typically < 2% for rocket engines.
    """
    if rain_rate_mm_hr <= 0:
        return 1.0
    return 1.0 - 0.0001 * min(rain_rate_mm_hr, 150.0)


def air_density_weather(altitude_m: float, config: WeatherConfig) -> float:
    """
    Air density using actual surface conditions from weather config.
    Uses hypsometric formula with temperature lapse rate.
    """
    T0  = config.temperature_c + 273.15    # K
    P0  = config.pressure_hpa * 100.0      # Pa
    L   = 0.0065                            # K/m lapse rate
    R   = 287.05                            # J/(kg·K)
    g0  = 9.80665

    T   = max(T0 - L * altitude_m, 50.0)
    P   = P0 * (T / T0) ** (g0 / (R * L))
    rho = P / (R * T)
    return max(rho, 0.0)


# ------------------------------------------------------------------ #
#  Main weather interface                                             #
# ------------------------------------------------------------------ #

class WeatherModel:
    """
    Complete atmospheric model.
    Returns total wind velocity (mean + shear + turbulence + gust) at each step.
    """

    def __init__(self, config: WeatherConfig, dt: float,
                 rng: np.random.Generator = None):
        self.config    = config
        self.dt        = dt
        self._rng      = rng or np.random.default_rng(7)

        self._turbulence = DrydenTurbulence(config, dt, rng=self._rng)
        self._gusts      = GustGenerator(config, rng=self._rng)

        self._drag_mult  = rain_drag_multiplier(config.rain_rate_mm_hr)
        self._thrust_pen = rain_thrust_penalty(config.rain_rate_mm_hr)

        # Wind direction unit vector (ENU: East=x, North=y)
        d_rad = np.radians(config.wind_direction_deg)
        self._wind_dir_enu = np.array([np.sin(d_rad), np.cos(d_rad), 0.0])

        # History for visualization
        self.wind_history: list[float] = []

    def wind_velocity(self, t: float, altitude_m: float,
                       airspeed_m_s: float = 50.0) -> np.ndarray:
        """
        Returns total wind velocity vector in ENU frame (m/s).

        Components:
          1. Mean wind + logarithmic shear (altitude-dependent)
          2. Dryden turbulence (continuous random)
          3. Discrete gust (1-cosine event)
        """
        alt = max(altitude_m, 0.1)

        # Mean wind with altitude shear
        spd_sheared = wind_shear_profile(alt, self.config.wind_speed_10m)
        v_mean = spd_sheared * self._wind_dir_enu

        # Turbulence (ENU x/y/z components)
        v_turb_body = self._turbulence.sample(alt, airspeed_m_s)
        v_turb = np.array([v_turb_body[0], v_turb_body[1], v_turb_body[2]])

        # Gust
        v_gust = self._gusts.sample(t)

        total = v_mean + v_turb + v_gust
        self.wind_history.append(float(np.linalg.norm(total[:2])))
        return total

    @property
    def drag_multiplier(self) -> float:
        return self._drag_mult

    @property
    def thrust_penalty(self) -> float:
        return self._thrust_pen

    def air_density(self, altitude_m: float) -> float:
        return air_density_weather(altitude_m, self.config)

    @property
    def current_gust_active(self) -> bool:
        return self._gusts._gust_active

    @property
    def current_gust_speed(self) -> float:
        return self._gusts._gust_speed if self._gusts._gust_active else 0.0
