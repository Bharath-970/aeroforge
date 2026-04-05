"""
AERO — Autonomous rocket landing + satellite collision avoidance
========================================================================

Usage:
    python main.py landing              # standalone landing sim
    python main.py orbit                # orbital ops (requires Space-Track creds)
    python main.py mission              # full integrated mission
    python main.py landing --pid        # use PID instead of LQR
    python main.py orbit --norad 25544  # track ISS specifically

Setup:
    1. pip install -r requirements.txt
    2. cp config/.env.example config/.env
    3. Add your Space-Track credentials to config/.env
       (free account at https://www.space-track.org/auth/createAccount)
    4. python main.py mission
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def run_landing(controller: str = "lqr", plot: bool = True) -> None:
    """Standalone autonomous landing simulation."""
    from physics.rocket import Rocket
    from hal.sim_hal import SimSensors, SimActuators
    from hal.base import HAL
    from mission.landing import LandingDirector
    from telemetry.logger import TelemetryLogger
    from viz.plot import plot_landing

    console.print(Panel(
        f"[bold green]AUTONOMOUS LANDING[/bold green]\n"
        f"Controller: [cyan]{controller.upper()}[/cyan]\n"
        f"Noise model: IMU + GPS + Baro (real sensor specs)\n"
        f"Estimator: Extended Kalman Filter",
        title="AERO", border_style="green"
    ))

    rng = np.random.default_rng(42)
    rocket = Rocket(rng=rng)

    # Start at 2 km altitude, falling at 200 m/s
    rocket.reset(altitude=2000.0, velocity=-200.0)

    ps = rocket.physics_state
    sensors   = SimSensors(ps, rng=rng)
    actuators = SimActuators(ps)
    hal       = HAL(sensors, actuators)

    Path("logs").mkdir(exist_ok=True)
    with TelemetryLogger("logs/landing") as logger:
        def on_telem(t):
            logger.log_landing(t)
            if int(t.time * 20) % 20 == 0:  # print every second
                console.print(
                    f"  T+{t.time:6.1f}s │ {t.phase:20s} │ "
                    f"Alt: {t.altitude:7.1f}m │ "
                    f"Vz: {t.velocity_z:+6.2f}m/s │ "
                    f"Thr: {t.throttle:.2f} │ "
                    f"Fuel: {t.fuel_mass:.0f}kg"
                )

        director = LandingDirector(
            hal=hal,
            target_landing_pos=np.zeros(3),
            controller_type=controller,
            telemetry_callback=on_telem,
        )

        success = director.run(max_duration_s=300.0)

    status = "[bold green]LANDED SUCCESSFULLY[/bold green]" if success \
             else "[bold red]ABORT[/bold red]"
    console.print(f"\n{status}")

    # Summarize
    if director.telemetry:
        last = director.telemetry[-1]
        table = Table(title="Landing Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Final altitude",   f"{last.altitude:.2f} m")
        table.add_row("Touchdown velocity",f"{last.velocity_z:.3f} m/s")
        table.add_row("Fuel remaining",   f"{last.fuel_mass:.1f} kg")
        table.add_row("Controller",       controller.upper())
        table.add_row("Duration",         f"{last.time:.1f} s")
        console.print(table)

    if plot:
        Path("plots").mkdir(exist_ok=True)
        plot_landing(director.telemetry, save_path="plots/landing.png")


def run_orbit(norad_id: int = None, plot: bool = True) -> None:
    """Orbital operations — real TLE data, conjunction screening."""
    from satellite.spacetrack import SpaceTrackClient
    from mission.orbit_ops import OrbitalMission
    from viz.plot import plot_conjunction_risk

    console.print(Panel(
        "[bold cyan]ORBITAL CONJUNCTION SCREENING[/bold cyan]\n"
        "Data source: Space-Track.org (US Space Surveillance Network)\n"
        "Propagator:  SGP4 (AFSPC reference implementation)\n"
        "Window:      72 hours",
        title="AERO", border_style="cyan"
    ))

    try:
        client = SpaceTrackClient()
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        return

    mission = OrbitalMission(
        spacetrack_client=client,
        asset_norad_id=norad_id,
        asset_altitude_m=400_000.0 if not norad_id else None,
    )

    mission.initialize()
    conjunctions = mission.run_conjunction_screen()

    # Print results
    table = Table(title=f"Conjunction Report ({len(conjunctions)} events)")
    table.add_column("Threat", style="white")
    table.add_column("TCA (UTC)", style="dim")
    table.add_column("Miss Dist", style="cyan")
    table.add_column("Pc", style="yellow")
    table.add_column("Risk", style="bold")

    for c in conjunctions[:20]:  # top 20
        risk_color = {"RED": "red", "YELLOW": "yellow", "GREEN": "green"}[c.risk_level]
        table.add_row(
            c.threat_name[:20],
            c.tca.strftime("%m-%d %H:%M"),
            f"{c.miss_distance_m:.0f} m",
            f"{c.collision_probability:.2e}",
            f"[{risk_color}]{c.risk_level}[/{risk_color}]",
        )
    console.print(table)

    if plot and conjunctions:
        Path("plots").mkdir(exist_ok=True)
        plot_conjunction_risk(conjunctions[:20], save_path="plots/conjunctions.png")


def run_mission(controller: str = "lqr", norad_id: int = None,
                plot: bool = True) -> None:
    """Full integrated mission: launch → deploy → track → land."""
    from mission.integrated import IntegratedMission
    from satellite.spacetrack import SpaceTrackClient

    console.print(Panel(
        "[bold magenta]INTEGRATED MISSION[/bold magenta]\n"
        "LAUNCH → PAYLOAD DEPLOY → ORBIT INSERT\n"
        "→ CONJUNCTION SCREEN → AVOIDANCE → LANDING",
        title="AERO", border_style="magenta"
    ))

    try:
        client = SpaceTrackClient()
    except ValueError:
        console.print("[yellow]No Space-Track credentials — running without real orbit data[/yellow]")
        client = None

    mission = IntegratedMission(
        spacetrack_client=client,
        controller_type=controller,
    )

    summary = mission.run()

    # Print mission timeline
    console.print("\n[bold]Mission Timeline[/bold]")
    table = Table()
    table.add_column("T+ (s)", style="dim")
    table.add_column("Phase", style="cyan")
    table.add_column("Event", style="white")
    for t, phase, msg in summary["events"]:
        table.add_row(f"{t:.1f}", phase, msg)
    console.print(table)

    # Orbit summary
    if summary.get("orbit"):
        o = summary["orbit"]
        console.print(f"\n[cyan]Orbit Ops:[/cyan] "
                      f"{o.get('total_conjunctions', 0)} conjunctions  "
                      f"({o.get('red', 0)} RED)  "
                      f"{len(o.get('maneuvers', []))} maneuvers executed")

    # Landing summary
    l = summary["landing"]
    status = "[green]SUCCESS[/green]" if l["success"] else "[red]ABORT[/red]"
    console.print(f"[cyan]Landing:[/cyan] {status}  "
                  f"controller={l['controller'].upper()}")


def main():
    parser = argparse.ArgumentParser(
        description="AERO — Autonomous Rocket + Satellite System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command")

    # Landing
    p_land = subparsers.add_parser("landing", help="Standalone landing simulation")
    p_land.add_argument("--pid", action="store_true", help="Use PID instead of LQR")
    p_land.add_argument("--no-plot", action="store_true")

    # Orbit
    p_orbit = subparsers.add_parser("orbit", help="Orbital conjunction screening")
    p_orbit.add_argument("--norad", type=int, default=None,
                         help="NORAD catalog ID of asset satellite")
    p_orbit.add_argument("--no-plot", action="store_true")

    # Mission
    p_mission = subparsers.add_parser("mission", help="Full integrated mission")
    p_mission.add_argument("--pid", action="store_true")
    p_mission.add_argument("--norad", type=int, default=None)
    p_mission.add_argument("--no-plot", action="store_true")

    args = parser.parse_args()

    if args.command == "landing":
        run_landing(
            controller="pid" if args.pid else "lqr",
            plot=not args.no_plot,
        )
    elif args.command == "orbit":
        run_orbit(
            norad_id=args.norad,
            plot=not args.no_plot,
        )
    elif args.command == "mission":
        run_mission(
            controller="pid" if args.pid else "lqr",
            norad_id=getattr(args, "norad", None),
            plot=not args.no_plot,
        )
    else:
        parser.print_help()
        console.print("\n[dim]Quick start:[/dim]")
        console.print("  python main.py landing          # test the landing controller")
        console.print("  python main.py orbit            # real satellite conjunction data")
        console.print("  python main.py mission          # full end-to-end mission")


if __name__ == "__main__":
    main()
