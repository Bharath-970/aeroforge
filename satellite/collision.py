"""
Collision detection and avoidance maneuver planning.

Algorithm mirrors the NASA CARA (Conjunction Assessment Risk Analysis) process:
  1. Propagate all tracked objects over a time window
  2. Find closest approach (TCA — Time of Closest Approach)
  3. Compute miss distance and collision probability
  4. If probability exceeds threshold, plan avoidance maneuver (Δv)

Avoidance maneuver strategy:
  - Along-track: most fuel-efficient (changes orbital period)
  - Radial:      quicker response but less efficient
  - Out-of-plane: last resort (highest Δv cost)

References:
  NASA CARA Handbook (public)
  "Methods for Computation of Collision Probability" — Alfano 2005
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
from config.constants import COLLISION_WARNING_DISTANCE, AVOIDANCE_DELTA_V


@dataclass
class ConjunctionEvent:
    """A detected close approach between two objects."""
    asset_name: str
    threat_name: str
    tca: datetime                    # Time of Closest Approach
    miss_distance_m: float           # minimum separation at TCA
    collision_probability: float     # Pc (dimensionless)
    relative_velocity: float         # m/s at TCA
    asset_pos_tca: np.ndarray = field(default_factory=lambda: np.zeros(3))
    asset_vel_tca: np.ndarray = field(default_factory=lambda: np.zeros(3))
    threat_pos_tca: np.ndarray = field(default_factory=lambda: np.zeros(3))
    threat_vel_tca: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def is_red(self) -> bool:
        """Red: immediate maneuver required."""
        return self.collision_probability > 1e-4 or self.miss_distance_m < 200

    @property
    def is_yellow(self) -> bool:
        """Yellow: monitor closely."""
        return (1e-5 < self.collision_probability <= 1e-4 or
                200 <= self.miss_distance_m < COLLISION_WARNING_DISTANCE)

    @property
    def risk_level(self) -> str:
        if self.is_red:    return "RED"
        if self.is_yellow: return "YELLOW"
        return "GREEN"


@dataclass
class AvoidanceManeuver:
    """A planned avoidance delta-v maneuver."""
    burn_time: datetime          # when to execute
    delta_v_eci: np.ndarray      # Δv vector in ECI (m/s)
    delta_v_mag: float           # |Δv| in m/s
    maneuver_type: str           # "along_track", "radial", "out_of_plane"
    new_miss_distance_m: float   # projected miss distance after maneuver
    fuel_cost_kg: float          # estimated fuel consumed

    @property
    def delta_v_str(self) -> str:
        dv = self.delta_v_eci
        return f"[{dv[0]:.3f}, {dv[1]:.3f}, {dv[2]:.3f}] m/s"


class ConjunctionScreener:
    """
    Screens a fleet of objects against a primary asset.
    Finds all conjunctions within a time window.
    """

    def __init__(self,
                 warning_distance_m: float = COLLISION_WARNING_DISTANCE,
                 time_step_s: float = 30.0):
        self.warning_distance_m = warning_distance_m
        self.dt = time_step_s

    def screen(self,
               asset_times_s: np.ndarray,
               asset_positions: np.ndarray,
               asset_velocities: np.ndarray,
               fleet_positions: dict[str, np.ndarray],
               fleet_velocities: dict[str, np.ndarray],
               start_time: datetime,
               asset_name: str = "ASSET") -> list[ConjunctionEvent]:
        """
        Screen all fleet objects against the asset trajectory.

        asset_positions:  (N, 3) array of ECI positions over time window
        fleet_positions:  {name: (N, 3)} array for each object
        Returns list of ConjunctionEvent, sorted by miss distance.
        """
        conjunctions = []

        for threat_name, threat_pos in fleet_positions.items():
            threat_vel = fleet_velocities.get(threat_name, np.zeros_like(threat_pos))

            # Interpolate to same time grid if needed
            n = min(len(asset_positions), len(threat_pos))

            separations = np.linalg.norm(
                asset_positions[:n] - threat_pos[:n], axis=1
            )

            min_idx = np.argmin(separations)
            min_dist = separations[min_idx]

            if min_dist > self.warning_distance_m:
                continue

            # Refine TCA with quadratic fit around minimum
            min_idx, refined_dist = self._refine_tca(separations, min_idx)

            tca = start_time + timedelta(seconds=asset_times_s[min_idx])

            # Relative velocity at TCA
            rel_vel = np.linalg.norm(
                asset_velocities[min_idx] - threat_vel[min_idx]
            )

            # Collision probability (Laplace approximation, Foster 1992)
            pc = self._collision_probability(refined_dist, rel_vel)

            conjunctions.append(ConjunctionEvent(
                asset_name=asset_name,
                threat_name=threat_name,
                tca=tca,
                miss_distance_m=refined_dist,
                collision_probability=pc,
                relative_velocity=rel_vel,
                asset_pos_tca=asset_positions[min_idx].copy(),
                asset_vel_tca=asset_velocities[min_idx].copy(),
                threat_pos_tca=threat_pos[min_idx].copy(),
                threat_vel_tca=threat_vel[min_idx].copy(),
            ))

        conjunctions.sort(key=lambda c: c.miss_distance_m)
        return conjunctions

    def _refine_tca(self, separations: np.ndarray,
                    min_idx: int) -> tuple[int, float]:
        """Quadratic interpolation around minimum separation."""
        if min_idx == 0 or min_idx >= len(separations) - 1:
            return min_idx, separations[min_idx]
        y0 = separations[min_idx - 1]
        y1 = separations[min_idx]
        y2 = separations[min_idx + 1]
        # Parabola minimum
        denom = 2 * (y0 - 2*y1 + y2)
        if abs(denom) < 1e-10:
            return min_idx, y1
        offset = (y0 - y2) / denom
        refined = y1 - (y0 - y2)**2 / (8 * (y0 - 2*y1 + y2))
        return min_idx, max(0.0, refined)

    def _collision_probability(self, miss_distance_m: float,
                                rel_velocity_m_s: float,
                                combined_radius_m: float = 10.0,
                                sigma_m: float = 500.0) -> float:
        """
        Simplified collision probability (Chan 1997).
        sigma_m: 1-sigma position uncertainty (covariance not available from TLE).
        """
        from scipy.special import erf
        x = miss_distance_m / (np.sqrt(2) * sigma_m)
        area = np.pi * combined_radius_m**2
        pc = (area / (2 * np.pi * sigma_m**2)) * np.exp(-0.5 * (miss_distance_m / sigma_m)**2)
        return float(np.clip(pc, 0, 1))


class AvoidancePlanner:
    """
    Plans collision avoidance maneuvers.
    Selects optimal maneuver type and direction.
    """

    def __init__(self, dry_mass_kg: float = 10.0, isp_s: float = 220.0):
        self.dry_mass = dry_mass_kg
        self.isp      = isp_s

    def plan(self, conjunction: ConjunctionEvent,
             lead_time_s: float = 3600.0) -> AvoidanceManeuver:
        """
        Plan avoidance maneuver to be executed `lead_time_s` before TCA.

        Strategy selection:
          - Along-track burn preferred (most efficient)
          - Burn direction chosen to increase miss distance
        """
        r = conjunction.asset_pos_tca
        v = conjunction.asset_vel_tca

        # RTN (Radial-Transverse-Normal) unit vectors
        r_hat = r / np.linalg.norm(r)                        # radial
        t_hat = v / np.linalg.norm(v)                        # along-track
        n_hat = np.cross(r_hat, t_hat)                       # normal
        n_hat /= np.linalg.norm(n_hat)

        threat_r = conjunction.threat_pos_tca

        # Determine burn direction: burn away from threat along track
        rel_pos = threat_r - r
        along_track_sign = -np.sign(np.dot(rel_pos, t_hat))

        dv_mag = AVOIDANCE_DELTA_V
        dv_eci = along_track_sign * dv_mag * t_hat

        # Estimate new miss distance (rough: Δd ≈ dv * lead_time * sin(angle))
        new_miss = conjunction.miss_distance_m + dv_mag * lead_time_s * 0.1

        # Tsiolkovsky fuel cost
        fuel_kg = self.dry_mass * (np.exp(dv_mag / (self.isp * 9.80665)) - 1)

        burn_time = conjunction.tca - timedelta(seconds=lead_time_s)

        return AvoidanceManeuver(
            burn_time=burn_time,
            delta_v_eci=dv_eci,
            delta_v_mag=dv_mag,
            maneuver_type="along_track",
            new_miss_distance_m=new_miss,
            fuel_cost_kg=fuel_kg,
        )

    def plan_radial(self, conjunction: ConjunctionEvent,
                    lead_time_s: float = 1800.0) -> AvoidanceManeuver:
        """Radial burn — faster response but higher Δv cost."""
        r = conjunction.asset_pos_tca
        r_hat = r / np.linalg.norm(r)
        dv_mag = AVOIDANCE_DELTA_V * 1.5

        threat_r = conjunction.threat_pos_tca
        rel_pos = threat_r - r
        radial_sign = -np.sign(np.dot(rel_pos, r_hat))

        dv_eci = radial_sign * dv_mag * r_hat
        new_miss = conjunction.miss_distance_m + dv_mag * lead_time_s * 0.05
        fuel_kg = self.dry_mass * (np.exp(dv_mag / (self.isp * 9.80665)) - 1)

        return AvoidanceManeuver(
            burn_time=conjunction.tca - timedelta(seconds=lead_time_s),
            delta_v_eci=dv_eci,
            delta_v_mag=dv_mag,
            maneuver_type="radial",
            new_miss_distance_m=new_miss,
            fuel_cost_kg=fuel_kg,
        )
