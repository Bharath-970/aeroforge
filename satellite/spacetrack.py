"""
Space-Track.org API client.

Fetches real TLE data from the US Space Surveillance Network.
Same data feed used by NASA, ESA, SpaceX.

API docs: https://www.space-track.org/documentation

Usage:
    from satellite.spacetrack import SpaceTrackClient
    client = SpaceTrackClient()              # reads creds from .env
    tles = client.get_tle_leo(limit=200)    # LEO objects
    cdms = client.get_conjunctions()        # collision warnings
"""

import os
import time
import json
import requests
from typing import Optional
from dotenv import load_dotenv
from config.constants import SPACETRACK_LOGIN_URL, SPACETRACK_QUERY_URL, SPACETRACK_BASE_URL

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))


class SpaceTrackClient:
    """
    Authenticated session with Space-Track.org.
    Session cookie persists across calls.
    Respects rate limits: max 30 requests/minute, 300/hour.
    """

    MIN_REQUEST_INTERVAL = 2.0  # seconds between requests (conservative)

    def __init__(self,
                 username: str = None,
                 password: str = None):
        self._username = username or os.getenv("SPACETRACK_USERNAME")
        self._password = password or os.getenv("SPACETRACK_PASSWORD")

        if not self._username or not self._password:
            raise ValueError(
                "Space-Track credentials not found.\n"
                "Set SPACETRACK_USERNAME and SPACETRACK_PASSWORD in config/.env\n"
                "Free account: https://www.space-track.org/auth/createAccount"
            )

        self._session = requests.Session()
        self._logged_in = False
        self._last_request = 0.0

    def _login(self) -> None:
        resp = self._session.post(SPACETRACK_LOGIN_URL, data={
            "identity": self._username,
            "password": self._password,
        })
        resp.raise_for_status()
        self._logged_in = True

    def _get(self, url: str) -> requests.Response:
        if not self._logged_in:
            self._login()

        # Rate limit
        elapsed = time.time() - self._last_request
        if elapsed < self.MIN_REQUEST_INTERVAL:
            time.sleep(self.MIN_REQUEST_INTERVAL - elapsed)

        resp = self._session.get(url)
        self._last_request = time.time()

        # Re-authenticate if session expired
        if resp.status_code == 401:
            self._logged_in = False
            self._login()
            resp = self._session.get(url)

        resp.raise_for_status()
        return resp

    # ------------------------------------------------------------------ #
    #  TLE queries                                                         #
    # ------------------------------------------------------------------ #

    def get_tle_by_norad(self, norad_id: int) -> Optional[dict]:
        """Fetch latest TLE for a specific NORAD catalog ID."""
        url = (f"{SPACETRACK_QUERY_URL}/class/gp/NORAD_CAT_ID/{norad_id}"
               f"/orderby/EPOCH desc/limit/1/format/json")
        resp = self._get(url)
        data = resp.json()
        return data[0] if data else None

    def get_tle_leo(self, limit: int = 500,
                    min_alt_km: int = 200,
                    max_alt_km: int = 2000) -> list[dict]:
        """
        Fetch TLEs for LEO objects (satellites + tracked debris).
        Filters by mean motion (corresponding to altitude range).
        """
        # Mean motion (rev/day) range for LEO
        # v = sqrt(mu/r), T = 2*pi*r/v, n = 86400/T
        import math, numpy as np
        from config.constants import EARTH_MU, EARTH_RADIUS_M
        def alt_to_mm(alt_km):
            r = EARTH_RADIUS_M + alt_km * 1000
            T = 2 * math.pi * math.sqrt(r**3 / EARTH_MU)
            return 86400 / T  # rev/day

        mm_min = alt_to_mm(max_alt_km)
        mm_max = alt_to_mm(min_alt_km)

        url = (f"{SPACETRACK_QUERY_URL}/class/gp"
               f"/MEAN_MOTION/%3E{mm_min:.2f}"
               f"/MEAN_MOTION/%3C{mm_max:.2f}"
               f"/OBJECT_TYPE/PAYLOAD,DEBRIS,ROCKET BODY,UNKNOWN"
               f"/orderby/EPOCH desc"
               f"/limit/{limit}"
               f"/format/json")
        resp = self._get(url)
        return resp.json()

    def get_tle_near_iss(self, distance_km: int = 50, limit: int = 100) -> list[dict]:
        """
        Fetch TLEs of objects with similar orbital parameters to ISS.
        ISS NORAD ID: 25544
        """
        iss = self.get_tle_by_norad(25544)
        if not iss:
            return []

        inc = float(iss["INCLINATION"])
        mm  = float(iss["MEAN_MOTION"])

        url = (f"{SPACETRACK_QUERY_URL}/class/gp"
               f"/INCLINATION/%3E{inc - 2:.1f}"
               f"/INCLINATION/%3C{inc + 2:.1f}"
               f"/MEAN_MOTION/%3E{mm - 0.1:.2f}"
               f"/MEAN_MOTION/%3C{mm + 0.1:.2f}"
               f"/orderby/EPOCH desc"
               f"/limit/{limit}"
               f"/format/json")
        resp = self._get(url)
        return resp.json()

    def get_conjunctions(self, limit: int = 20,
                          max_probability: float = 1e-3) -> list[dict]:
        """
        Fetch Conjunction Data Messages (CDMs) — real collision warnings.
        These are the same warnings NASA CARA monitors operationally.
        """
        url = (f"{SPACETRACK_QUERY_URL}/class/cdm_public"
               f"/COLLISION_PROBABILITY/%3E0"
               f"/orderby/CREATION_DATE desc"
               f"/limit/{limit}"
               f"/format/json")
        resp = self._get(url)
        return resp.json()

    def get_iss_tle(self) -> Optional[dict]:
        """Convenience: fetch ISS TLE."""
        return self.get_tle_by_norad(25544)

    def get_starlink_tles(self, limit: int = 100) -> list[dict]:
        """Fetch Starlink constellation TLEs."""
        url = (f"{SPACETRACK_QUERY_URL}/class/gp"
               f"/OBJECT_NAME/STARLINK~~"
               f"/orderby/EPOCH desc"
               f"/limit/{limit}"
               f"/format/json")
        resp = self._get(url)
        return resp.json()
