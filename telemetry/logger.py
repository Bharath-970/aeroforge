"""
Telemetry logger.

Writes structured logs in two formats:
  1. CSV  — human-readable, easy to open in Excel/pandas
  2. Binary (.bin) — compact, same format as ArduPilot .bin logs
     (allows replay in Mission Planner / MAVExplorer)

Usage:
    logger = TelemetryLogger("logs/mission_001")
    logger.log_landing(telem)
    logger.log_conjunction(event)
    logger.close()
"""

import csv
import struct
import os
import time
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone


class TelemetryLogger:

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.base_path.parent.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._csv_path = self.base_path.parent / f"{self.base_path.name}_{ts}.csv"
        self._bin_path = self.base_path.parent / f"{self.base_path.name}_{ts}.bin"

        self._csv_file = open(self._csv_path, "w", newline="")
        self._bin_file = open(self._bin_path, "wb")
        self._csv_writer = None

        # Binary format: fixed 64-byte record
        # [magic(4B)][type(1B)][time_s(8B)][data(51B)]
        self.MAGIC = b'\xA3\x95\x00\x01'

        # Conjunction log (separate CSV)
        self._conj_path = self.base_path.parent / f"{self.base_path.name}_{ts}_conjunctions.csv"
        self._conj_file = open(self._conj_path, "w", newline="")
        self._conj_writer = None

    def log_landing(self, telem) -> None:
        """Log a LandingTelemetry dataclass instance."""
        row = asdict(telem) if hasattr(telem, '__dataclass_fields__') else vars(telem)

        if self._csv_writer is None:
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=row.keys())
            self._csv_writer.writeheader()

        self._csv_writer.writerow(row)

        # Binary record (type 0x01 = landing)
        self._write_binary(0x01, telem.time, [
            telem.altitude,
            telem.velocity_z,
            telem.throttle,
            telem.gimbal_pitch,
            telem.gimbal_yaw,
            telem.fuel_mass,
        ])

    def log_conjunction(self, event) -> None:
        """Log a ConjunctionEvent."""
        row = {
            "threat_name":           event.threat_name,
            "tca_utc":               event.tca.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "miss_distance_m":       event.miss_distance_m,
            "collision_probability": event.collision_probability,
            "relative_velocity_ms":  event.relative_velocity,
            "risk_level":            event.risk_level,
        }

        if self._conj_writer is None:
            self._conj_writer = csv.DictWriter(self._conj_file, fieldnames=row.keys())
            self._conj_writer.writeheader()

        self._conj_writer.writerow(row)

    def log_maneuver(self, maneuver) -> None:
        """Log an AvoidanceManeuver to the main CSV."""
        dv = maneuver.delta_v_eci
        row = {
            "type":       "MANEUVER",
            "time":       maneuver.burn_time.timestamp(),
            "dv_x":       dv[0],
            "dv_y":       dv[1],
            "dv_z":       dv[2],
            "dv_mag":     maneuver.delta_v_mag,
            "maneuver_type": maneuver.maneuver_type,
            "fuel_cost_kg":  maneuver.fuel_cost_kg,
        }
        # Append to conjunction log
        if self._conj_writer:
            pass  # Different columns, skip
        with open(str(self._conj_path).replace("conjunctions", "maneuvers"), "a",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)

    def log_event(self, time_s: float, phase: str, message: str) -> None:
        """Log a mission event (phase transition, etc.)."""
        row = {"time_s": time_s, "phase": phase, "message": message}
        # Append to a separate events file
        events_path = str(self._csv_path).replace(".csv", "_events.csv")
        with open(events_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)

    def _write_binary(self, record_type: int, time_s: float,
                       values: list[float]) -> None:
        """Write a 64-byte binary telemetry record."""
        # Pack: magic(4) + type(1) + time(8) + 6 floats(4 each) = 37 bytes, pad to 64
        packed = struct.pack("<4sBd6f",
                             self.MAGIC,
                             record_type,
                             time_s,
                             *values)
        padding = b'\x00' * (64 - len(packed))
        self._bin_file.write(packed + padding)

    def close(self) -> None:
        self._csv_file.flush()
        self._csv_file.close()
        self._bin_file.flush()
        self._bin_file.close()
        self._conj_file.flush()
        self._conj_file.close()
        print(f"[LOG] Telemetry saved:")
        print(f"  CSV:          {self._csv_path}")
        print(f"  Binary:       {self._bin_path}")
        print(f"  Conjunctions: {self._conj_path}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
