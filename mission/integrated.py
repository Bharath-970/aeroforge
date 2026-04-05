"""
Integrated mission: Launch → Deploy → Track → Avoid

This is the "elite" layer — systems thinking.

Sequence:
  1. LAUNCH     — rocket ascent phase (vertical)
  2. PAYLOAD_SEP— payload separates at target altitude
  3. ORBIT_INSERT— satellite circularizes into target orbit
  4. TRACK      — screen for conjunctions using real Space-Track data
  5. AVOID      — execute avoidance maneuver if needed
  6. RECOVERY   — rocket returns and lands autonomously

All events are logged with timestamps and telemetry.
"""

import numpy as np
from datetime import datetime, timezone
from enum import Enum, auto
from dataclasses import dataclass

from physics.rocket import Rocket
from physics.orbit import OrbitalBody, circular_orbit_velocity, keplerian_to_eci
from hal.sim_hal import SimSensors, SimActuators
from hal.base import HAL
from mission.landing import LandingDirector
from mission.orbit_ops import OrbitalMission
from config.constants import (
    EARTH_RADIUS_M, TARGET_ORBIT_ALTITUDE,
    CONTROL_DT, G0
)


class MissionPhase(Enum):
    PRE_LAUNCH   = auto()
    ASCENT       = auto()
    PAYLOAD_SEP  = auto()
    ORBIT_INSERT = auto()
    TRACK        = auto()
    AVOID        = auto()
    REENTRY      = auto()
    LANDING      = auto()
    COMPLETE     = auto()
    ABORT        = auto()


@dataclass
class MissionEvent:
    time_s: float
    phase: str
    message: str
    data: dict = None


class IntegratedMission:
    """
    Full end-to-end mission director.

    Usage:
        mission = IntegratedMission(spacetrack_client=client)
        mission.run()
    """

    PAYLOAD_SEP_ALTITUDE = 200_000.0   # m (200 km — payload separation)
    ASCENT_BURNOUT_VEL   = 7_800.0     # m/s — orbital insertion velocity

    def __init__(self,
                 spacetrack_client=None,
                 target_orbit_alt: float = TARGET_ORBIT_ALTITUDE,
                 controller_type: str = "lqr",
                 rng: np.random.Generator = None):

        self.client = spacetrack_client
        self.target_orbit_alt = target_orbit_alt
        self.controller_type = controller_type
        self._rng = rng or np.random.default_rng(42)

        # Rocket
        self.rocket = Rocket(rng=self._rng)

        # Satellite (created at payload separation)
        self.satellite: OrbitalBody = None

        # Mission state
        self.phase = MissionPhase.PRE_LAUNCH
        self.events: list[MissionEvent] = []
        self.t = 0.0

        # Orbit ops
        self.orbit_mission: OrbitalMission = None

    # ------------------------------------------------------------------ #
    #  Main mission runner                                                 #
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """Execute full mission. Returns mission summary dict."""
        self._log(MissionPhase.PRE_LAUNCH, "Mission initialized")

        # Phase 1 + 2: Ascent to payload separation altitude
        ascent_telem = self._run_ascent()

        # Phase 3: Payload separation + orbit insertion
        satellite = self._separate_payload()

        # Phase 4 + 5: Orbital tracking and collision avoidance
        if self.client:
            orbit_result = self._run_orbit_ops(satellite)
        else:
            orbit_result = {"note": "No Space-Track client provided; orbit ops skipped"}

        # Phase 6 + 7: Rocket return and landing
        landing_result = self._run_landing()

        self.phase = MissionPhase.COMPLETE
        self._log(MissionPhase.COMPLETE, "Mission complete")

        return self._build_summary(ascent_telem, orbit_result, landing_result)

    # ------------------------------------------------------------------ #
    #  Phase implementations                                               #
    # ------------------------------------------------------------------ #

    def _run_ascent(self) -> list:
        """Ascent phase: vertical burn to payload separation altitude."""
        self.phase = MissionPhase.ASCENT
        self._log(self.phase, "Ignition — beginning ascent")

        self.rocket.reset(altitude=0.0, velocity=0.0)
        self.rocket.physics_state["armed"] = True
        telem = []

        dt = CONTROL_DT
        # Simple open-loop ascent profile: full throttle until sep altitude
        # In production this would be gravity-turn guidance
        max_steps = int(600 / dt)   # 10 min max ascent

        for _ in range(max_steps):
            alt = self.rocket.altitude
            fuel = self.rocket.fuel_mass

            # Throttle profile: full until near sep altitude, then cut
            if alt < self.PAYLOAD_SEP_ALTITUDE * 0.95:
                throttle = 1.0 if fuel > 10 else 0.0
            else:
                throttle = 0.0

            self.rocket.physics_state["cmd_throttle"] = throttle
            self.rocket.physics_state["cmd_gimbal_pitch"] = 0.0
            self.rocket.physics_state["cmd_gimbal_yaw"] = 0.0

            self.rocket.step(dt)
            self.t += dt

            telem.append({
                "t": self.t,
                "alt": self.rocket.altitude,
                "vel_z": self.rocket.velocity[2],
                "fuel": self.rocket.fuel_mass,
                "throttle": throttle,
            })

            if self.rocket.altitude >= self.PAYLOAD_SEP_ALTITUDE:
                break

            if self.rocket.altitude < -1.0:
                break

        self._log(self.phase, f"Ascent burnout @ {self.rocket.altitude/1000:.1f} km, "
                               f"v={self.rocket.velocity[2]:.0f} m/s")
        return telem

    def _separate_payload(self) -> OrbitalBody:
        """Create satellite from rocket state at separation altitude."""
        self.phase = MissionPhase.PAYLOAD_SEP
        alt = self.rocket.altitude

        # Convert rocket ENU state to ECI
        r_eci = np.array([EARTH_RADIUS_M + alt, 0.0, 0.0])
        v_circ = circular_orbit_velocity(alt)
        v_eci = np.array([0.0, v_circ, 0.0])

        # Add rocket's vertical velocity as insertion bonus
        v_eci[2] = self.rocket.velocity[2]

        self.satellite = OrbitalBody.from_eci(r_eci, v_eci, name="PAYLOAD")

        self._log(self.phase,
                  f"Payload separation @ {alt/1000:.1f} km  "
                  f"|v|={self.satellite.orbital_speed:.0f} m/s")

        # Circularize (Hohmann-like)
        self.phase = MissionPhase.ORBIT_INSERT
        dv1, dv2 = self._hohmann_to_target(self.satellite, self.target_orbit_alt)
        self._log(self.phase,
                  f"Orbit insertion: Δv1={dv1:.1f} m/s, Δv2={dv2:.1f} m/s")

        return self.satellite

    def _hohmann_to_target(self, body: OrbitalBody,
                            target_alt: float) -> tuple[float, float]:
        """Execute Hohmann transfer to target altitude."""
        from physics.orbit import hohmann_delta_v
        dv1, dv2 = hohmann_delta_v(body.altitude, target_alt)

        # Apply Δv1 (prograde burn at current position)
        v_hat = body.velocity / np.linalg.norm(body.velocity)
        body.apply_delta_v(v_hat * dv1)

        # Propagate half orbit to apoapsis
        half_period = np.pi * np.sqrt(
            ((EARTH_RADIUS_M + body.altitude) ** 3) / 3.986004418e14
        )
        body.propagate(half_period, dt=10.0)

        # Apply Δv2 (circularize at apoapsis)
        v_hat = body.velocity / np.linalg.norm(body.velocity)
        body.apply_delta_v(v_hat * dv2)

        return dv1, dv2

    def _run_orbit_ops(self, satellite: OrbitalBody) -> dict:
        """Screen for conjunctions and execute avoidance if needed."""
        self.phase = MissionPhase.TRACK
        self._log(self.phase, "Beginning conjunction screening")

        self.orbit_mission = OrbitalMission(
            spacetrack_client=self.client,
            asset_altitude_m=satellite.altitude,
        )
        self.orbit_mission.initialize()
        conjunctions = self.orbit_mission.run_conjunction_screen()

        result = {
            "total_conjunctions": len(conjunctions),
            "red": sum(1 for c in conjunctions if c.is_red),
            "yellow": sum(1 for c in conjunctions if c.is_yellow),
            "maneuvers": [],
        }

        # Execute avoidance for all RED conjunctions
        red_events = [c for c in conjunctions if c.is_red]
        if red_events:
            self.phase = MissionPhase.AVOID
            for event in red_events:
                self._log(self.phase,
                          f"AVOIDANCE: {event.threat_name}  "
                          f"TCA={event.tca.strftime('%H:%M UTC')}  "
                          f"Pc={event.collision_probability:.2e}")
                self.orbit_mission.execute_avoidance(event, satellite)
                result["maneuvers"].append({
                    "threat": event.threat_name,
                    "original_miss_m": event.miss_distance_m,
                })
        else:
            self._log(self.phase, "No RED conjunctions — no maneuver required")

        return result

    def _run_landing(self) -> dict:
        """Return rocket to launch site and land."""
        self.phase = MissionPhase.REENTRY
        self._log(self.phase, "Booster return — beginning landing sequence")

        # Reset rocket to high altitude with downward velocity (booster return)
        self.rocket.reset(altitude=self.PAYLOAD_SEP_ALTITUDE * 0.6,
                          velocity=-500.0)  # falling at 500 m/s

        ps = self.rocket.physics_state
        sim_sensors   = SimSensors(ps, rng=self._rng)
        sim_actuators = SimActuators(ps)
        hal = HAL(sim_sensors, sim_actuators)

        self.phase = MissionPhase.LANDING
        self._log(self.phase, "Initiating autonomous landing burn")

        director = LandingDirector(
            hal=hal,
            target_landing_pos=np.array([0.0, 0.0, 0.0]),
            controller_type=self.controller_type,
            dt=CONTROL_DT,
        )

        success = director.run(max_duration_s=300.0)
        n_telem = len(director.telemetry)
        final_alt = director.telemetry[-1].altitude if director.telemetry else None

        result = {
            "success": success,
            "touchdown_alt_m": final_alt,
            "telemetry_points": n_telem,
            "controller": self.controller_type,
        }

        status = "LANDED" if success else "ABORT"
        self._log(self.phase, f"Landing {status}  alt={final_alt:.1f}m")

        return result

    # ------------------------------------------------------------------ #
    #  Utilities                                                           #
    # ------------------------------------------------------------------ #

    def _log(self, phase: MissionPhase, message: str, data: dict = None):
        event = MissionEvent(
            time_s=self.t,
            phase=phase.name,
            message=message,
            data=data,
        )
        self.events.append(event)
        print(f"[T+{self.t:7.1f}s] [{phase.name:15s}] {message}")

    def _build_summary(self, ascent, orbit, landing) -> dict:
        return {
            "mission_time_s": self.t,
            "events": [(e.time_s, e.phase, e.message) for e in self.events],
            "ascent_points": len(ascent),
            "orbit": orbit,
            "landing": landing,
        }
