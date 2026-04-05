"""
Orbital operations mission.

Fetches real TLE data from Space-Track, propagates asset + threat fleet,
screens for conjunctions, plans and executes avoidance maneuvers.
"""

import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Optional

from satellite.spacetrack import SpaceTrackClient
from satellite.propagator import SGP4Satellite, SGP4Fleet
from satellite.collision import ConjunctionScreener, AvoidancePlanner, ConjunctionEvent
from physics.orbit import OrbitalBody, circular_orbit_velocity
from config.constants import EARTH_RADIUS_M, TARGET_ORBIT_ALTITUDE


class OrbitalMission:
    """
    Operates a satellite asset against a real debris/object catalog.

    Can use:
      a) A real satellite TLE (e.g. ISS or your own CubeSat)
      b) A simulated satellite inserted at a target orbit
    """

    SCREEN_WINDOW_HOURS = 72     # standard conjunction screening window
    SCREEN_DT_S         = 30.0   # time step for propagation

    def __init__(self,
                 spacetrack_client: SpaceTrackClient,
                 asset_norad_id: Optional[int] = None,
                 asset_altitude_m: Optional[float] = None):
        """
        asset_norad_id:   track a real satellite (e.g. 25544 = ISS)
        asset_altitude_m: or insert a simulated satellite at this altitude
        """
        self.client = spacetrack_client
        self.asset_norad = asset_norad_id
        self.asset_alt = asset_altitude_m or TARGET_ORBIT_ALTITUDE

        self.asset_sat: Optional[SGP4Satellite] = None
        self.asset_body: Optional[OrbitalBody] = None
        self.fleet: Optional[SGP4Fleet] = None

        self.screener = ConjunctionScreener()
        self.planner  = AvoidancePlanner()

        self.conjunctions: list[ConjunctionEvent] = []
        self.maneuvers_executed: list = []

    def initialize(self) -> None:
        """Load asset TLE and threat fleet from Space-Track."""
        print("[ORBIT] Fetching asset TLE from Space-Track...")
        if self.asset_norad:
            tle = self.client.get_tle_by_norad(self.asset_norad)
            if not tle:
                raise RuntimeError(f"No TLE found for NORAD {self.asset_norad}")
            self.asset_sat = SGP4Satellite(tle_dict=tle)
            print(f"[ORBIT] Asset: {self.asset_sat.name} "
                  f"@ {self.asset_sat.altitude_km:.0f} km")
        else:
            print(f"[ORBIT] Using simulated asset @ {self.asset_alt/1000:.0f} km")

        print("[ORBIT] Fetching LEO threat catalog from Space-Track...")
        threat_tles = self.client.get_tle_leo(limit=500)
        self.fleet = SGP4Fleet(threat_tles)
        print(f"[ORBIT] Loaded {len(self.fleet)} tracked objects")

    def run_conjunction_screen(self,
                                start_time: datetime = None,
                                window_hours: int = None) -> list[ConjunctionEvent]:
        """
        Propagate asset + fleet, screen for conjunctions.
        Returns all detected conjunction events.
        """
        if start_time is None:
            start_time = datetime.now(timezone.utc)
        if window_hours is None:
            window_hours = self.SCREEN_WINDOW_HOURS

        duration_s = window_hours * 3600.0
        dt = self.SCREEN_DT_S

        print(f"[ORBIT] Screening {window_hours}h window "
              f"({len(self.fleet)} objects)...")

        # Propagate asset
        if self.asset_sat:
            times_s, asset_pos, asset_vel = self.asset_sat.propagate_window(
                start_time, duration_s, dt
            )
            asset_name = self.asset_sat.name
        else:
            times_s, asset_pos, asset_vel = self._propagate_simulated_asset(
                start_time, duration_s, dt
            )
            asset_name = "SIMULATED_SAT"

        # Propagate threat fleet
        fleet_pos = {}
        fleet_vel = {}
        for sat in self.fleet.satellites:
            try:
                _, pos, vel = sat.propagate_window(start_time, duration_s, dt)
                fleet_pos[sat.name] = pos
                fleet_vel[sat.name] = vel
            except Exception:
                pass

        # Screen
        self.conjunctions = self.screener.screen(
            asset_times_s=times_s,
            asset_positions=asset_pos,
            asset_velocities=asset_vel,
            fleet_positions=fleet_pos,
            fleet_velocities=fleet_vel,
            start_time=start_time,
            asset_name=asset_name,
        )

        n_red    = sum(1 for c in self.conjunctions if c.is_red)
        n_yellow = sum(1 for c in self.conjunctions if c.is_yellow)
        print(f"[ORBIT] Screen complete: {len(self.conjunctions)} conjunctions "
              f"({n_red} RED, {n_yellow} YELLOW)")

        return self.conjunctions

    def execute_avoidance(self, conjunction: ConjunctionEvent,
                          orbital_body: OrbitalBody) -> None:
        """
        Plan and execute avoidance maneuver on the given OrbitalBody.
        """
        maneuver = self.planner.plan(conjunction)

        print(f"[ORBIT] AVOIDANCE MANEUVER")
        print(f"  Threat:       {conjunction.threat_name}")
        print(f"  TCA:          {conjunction.tca.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"  Miss dist:    {conjunction.miss_distance_m:.0f} m  → "
              f"{maneuver.new_miss_distance_m:.0f} m")
        print(f"  Δv:           {maneuver.delta_v_str}  ({maneuver.delta_v_mag:.3f} m/s)")
        print(f"  Fuel cost:    {maneuver.fuel_cost_kg*1000:.2f} g")

        orbital_body.apply_delta_v(maneuver.delta_v_eci)
        self.maneuvers_executed.append(maneuver)

    def _propagate_simulated_asset(self, start_time, duration_s, dt):
        """Propagate a circular LEO satellite using Keplerian physics."""
        from physics.orbit import keplerian_to_eci, derivatives
        import numpy as np

        r = EARTH_RADIUS_M + self.asset_alt
        v_circ = circular_orbit_velocity(self.asset_alt)

        # Equatorial circular orbit, starting at Greenwich meridian
        state = np.array([r, 0.0, 0.0, 0.0, v_circ, 0.0])

        n = int(duration_s / dt) + 1
        times_s = np.arange(n) * dt
        positions  = np.zeros((n, 3))
        velocities = np.zeros((n, 3))

        positions[0]  = state[0:3]
        velocities[0] = state[3:6]

        for i in range(1, n):
            # RK4
            def f(s): return derivatives(s)
            k1 = f(state)
            k2 = f(state + 0.5*dt*k1)
            k3 = f(state + 0.5*dt*k2)
            k4 = f(state + dt*k3)
            state += (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
            positions[i]  = state[0:3]
            velocities[i] = state[3:6]

        return times_s, positions, velocities
