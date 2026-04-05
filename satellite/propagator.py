"""
SGP4 orbital propagator.

SGP4 is the standard algorithm used by every space agency and operator
to propagate TLE data. The sgp4 Python library is a direct port of
the AFSPC reference implementation.

Converts TLE → position/velocity in ECI frame at any epoch.
"""

import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Optional
from sgp4.api import Satrec, WGS84
from sgp4.conveniences import sat_epoch_datetime


class SGP4Satellite:
    """
    Wraps sgp4.Satrec for a single satellite.
    Propagates forward from TLE epoch.
    """

    def __init__(self, tle_dict: dict = None,
                 line1: str = None, line2: str = None,
                 name: str = "UNKNOWN"):
        self.name = name

        if tle_dict is not None:
            # Space-Track JSON format
            self.name  = tle_dict.get("OBJECT_NAME", name).strip()
            self.norad = tle_dict.get("NORAD_CAT_ID", "?")
            line1 = tle_dict["TLE_LINE1"]
            line2 = tle_dict["TLE_LINE2"]
        elif line1 and line2:
            self.norad = line1[2:7].strip()
        else:
            raise ValueError("Provide either tle_dict or (line1, line2)")

        self._sat = Satrec.twoline2rv(line1, line2)
        self.epoch = sat_epoch_datetime(self._sat)

    def eci_at(self, t: datetime) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (position_m, velocity_m_s) in ECI frame at time t.
        """
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)

        # Minutes since J2000 epoch
        jd, fr = _datetime_to_jd(t)
        e, r_km, v_km_s = self._sat.sgp4(jd, fr)

        if e != 0:
            raise RuntimeError(f"SGP4 error code {e} for {self.name}")

        r_m = np.array(r_km) * 1000.0
        v_m = np.array(v_km_s) * 1000.0
        return r_m, v_m

    def propagate_window(self, start: datetime, duration_s: float,
                         dt_s: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
        """
        Propagate a time window.
        Returns (times, positions) where positions is (N, 3) in meters ECI.
        """
        n = int(duration_s / dt_s) + 1
        times = [start + timedelta(seconds=i * dt_s) for i in range(n)]
        positions = np.zeros((n, 3))
        velocities = np.zeros((n, 3))

        for i, t in enumerate(times):
            r, v = self.eci_at(t)
            positions[i]  = r
            velocities[i] = v

        return np.array([(t - start).total_seconds() for t in times]), positions, velocities

    @property
    def altitude_km(self) -> float:
        """Approximate altitude from TLE mean motion."""
        from config.constants import EARTH_MU, EARTH_RADIUS_M
        import math
        n_rad_s = self._sat.nm * (2 * math.pi / 86400)  # rev/day → rad/s
        a = (EARTH_MU / n_rad_s**2) ** (1/3)
        return (a - EARTH_RADIUS_M) / 1000.0


class SGP4Fleet:
    """
    Collection of SGP4 satellites.
    Used for conjunction screening — propagate all objects simultaneously.
    """

    def __init__(self, tle_list: list[dict]):
        self.satellites: list[SGP4Satellite] = []
        for tle in tle_list:
            try:
                self.satellites.append(SGP4Satellite(tle_dict=tle))
            except Exception:
                pass  # Skip malformed TLEs

    def positions_at(self, t: datetime) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """
        Returns {name: (pos_m, vel_m_s)} for all satellites at time t.
        """
        result = {}
        for sat in self.satellites:
            try:
                r, v = sat.eci_at(t)
                result[sat.name] = (r, v)
            except Exception:
                pass
        return result

    def __len__(self):
        return len(self.satellites)


def _datetime_to_jd(t: datetime) -> tuple[float, float]:
    """Convert datetime to Julian Date + fraction (for sgp4)."""
    # J2000 epoch: 2000-01-01 12:00:00 UTC = JD 2451545.0
    J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    delta = (t - J2000).total_seconds() / 86400.0
    jd = 2451545.0 + delta
    jd_int = float(int(jd))
    jd_frac = jd - jd_int
    return jd_int, jd_frac
