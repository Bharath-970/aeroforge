"""
Celestrak public TLE feed — no login required.
Same underlying data as Space-Track, updated every 2 hours.
Used as the demo / no-credentials fallback.

API: https://celestrak.org/SOCRATES/  (conjunction screening)
     https://celestrak.org/SPACEDATA/  (TLE catalogs)
"""

import requests
from satellite.propagator import SGP4Satellite, SGP4Fleet


CELESTRAK_BASE = "https://celestrak.org/SPACEDATA"
CELESTRAK_GP   = "https://celestrak.org/SPACEDATA/GP.php"


def _fetch_gp(query_params: dict, limit: int = 500) -> list[dict]:
    """Fetch GP (general perturbations) catalog in JSON format."""
    params = {**query_params, "FORMAT": "JSON"}
    resp = requests.get(CELESTRAK_GP, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data[:limit]


def get_active_satellites(limit: int = 500) -> list[dict]:
    """Active satellites (payloads in orbit)."""
    return _fetch_gp({"GROUP": "active"}, limit=limit)


def get_debris_leo(limit: int = 300) -> list[dict]:
    """LEO debris catalog."""
    return _fetch_gp({"GROUP": "cosmos-1408-debris"}, limit=limit)


def get_stations() -> list[dict]:
    """Space stations (ISS, Tiangong, etc.)."""
    return _fetch_gp({"GROUP": "stations"})


def get_starlink(limit: int = 200) -> list[dict]:
    """Starlink constellation."""
    return _fetch_gp({"GROUP": "starlink"}, limit=limit)


def get_iss_tle() -> dict | None:
    """Fetch ISS TLE specifically."""
    data = _fetch_gp({"CATNR": "25544"})
    return data[0] if data else None


def get_leo_catalog(limit: int = 400) -> list[dict]:
    """
    Mixed LEO catalog: active satellites + debris.
    Best for conjunction screening demo.
    """
    results = []
    try:
        results += _fetch_gp({"GROUP": "active"}, limit=200)
    except Exception:
        pass
    try:
        results += _fetch_gp({"GROUP": "cosmos-1408-debris"}, limit=200)
    except Exception:
        pass
    return results[:limit]


def build_fleet(limit: int = 400) -> SGP4Fleet:
    """Return a ready-to-use SGP4Fleet from Celestrak LEO data."""
    tles = get_leo_catalog(limit=limit)
    return SGP4Fleet(tles)
