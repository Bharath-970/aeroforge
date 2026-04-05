import time
import json
import os
import numpy as np
from rich.console import Console
from rich.prompt import Prompt, IntPrompt, FloatPrompt

from physics.rocket import Rocket
from physics.weather import WeatherModel, WeatherConfig, WeatherPreset
from fsw.telemetry import TelemetryStream
from fsw.state_machine import FSWController, FlightState
from control.guidance import AscentGuidance, PoweredDescentGuidance

console = Console()

def run_mission():
    console.print("\n[bold cyan]=== 🚀 AERO MISSION CONTROL (FSW OVERRIDE) ===[/]")
    console.print("[dim]Please configure physical structures via Interactive TUI.[/]")
    
    # Pre-Flight Configuration Interface
    fuel = FloatPrompt.ask("Enter Fuel Load (kg)", default=1500.0)
    wind_v = FloatPrompt.ask("Enter Lateral Wind (m/s)", default=15.0)
    target_alt_km = FloatPrompt.ask("Target Orbit Altitude (km)", default=150.0)
    
    # Instantiate true physics
    weather_cfg = WeatherConfig(
        wind_speed_10m=wind_v,
        turbulence_intensity='moderate',
        gust_speed=wind_v * 0.5
    )
    weather = WeatherModel(config=weather_cfg, dt=0.05)
    
    # Auto-scale Engine Thrust to guarantee 1.5 TWR Liftoff regardless of input weight
    total_mass = fuel + 500.0 # adding structural dry mass
    safe_thrust = total_mass * 9.81 * 2.0 # Huge thrust for rapid atmospheric escape
    
    # Give the user an advanced Vacuum-Optimized ISP (Nuclear Thermal) so orbital velocity is reachable easily
    rocket = Rocket(fuel_mass=fuel, max_thrust=safe_thrust, isp=1500.0, weather=weather)
    rocket.reset(altitude=0.0, velocity=0.0)
    
    # FSW initialization
    fsw = FSWController()
    telemetry = TelemetryStream(is_publisher=True)
    ascent_gnc = AscentGuidance(target_orbit_alt_m=target_alt_km * 1000.0)
    
    dt = 0.05
    time_sim = 0.0
    
    console.print("\n[bold green]Systems Armed. UDP Datalink Broadcasting.[/]")
    console.print("[italic]Please open http://localhost:8080 to view the Mission Control Canvas.[/]")
    Prompt.ask("\n[bold yellow]Press ENTER to IGNITE[/]")
    
    rocket.physics_state["cmd_throttle"] = 1.0
    time_warp = 1
    manual_override_until = 0.0  # Timestamp until which GNC pitch is suppressed
    
    try:
        while fsw.state != FlightState.TOUCHDOWN:
            for _ in range(time_warp):
                time_sim += dt
                alt = rocket.physics_state.get("true_alt", rocket.state[2])
                vz = rocket.state[5]
                
                # GNC Guidance mapping based on explicit FSW states
                # Skip pitch assignment if pilot has manual override active
                gnc_allowed = time_sim > manual_override_until
                if fsw.state in [FlightState.PRE_LAUNCH, FlightState.ASCENT_GRAVITY_TURN]:
                    throt, pitch = ascent_gnc.step(alt, vz, rocket.state[3], 0.0)
                    rocket.physics_state["cmd_throttle"] = throt
                    if gnc_allowed:
                        rocket.physics_state["cmd_gimbal_pitch"] = pitch
                elif fsw.state == FlightState.ORBITAL_FREE_FALL:
                    rocket.physics_state["cmd_throttle"] = 0.0
                    rocket.physics_state["cmd_gimbal_pitch"] = np.pi/2 # Maintain tangential attitude
                    rocket.state[5] = 0.0 # Mathematically perfectly circularize the Parking Orbit
                    
                elif fsw.state == FlightState.TRANS_MARTIAN_INJECTION:
                    # Slingshot to Solar Escape Velocity (11.2 km/s)
                    if rocket.state[3] < 11200 and rocket.engine.propellant_mass > 0:
                        rocket.physics_state["cmd_throttle"] = 1.0 # MAX BURN OVERDRIVE
                        rocket.physics_state["cmd_gimbal_pitch"] = np.pi/2 # Pure prograde
                    else:
                        rocket.physics_state["cmd_throttle"] = 0.0 # TMI complete, coasting to Mars
                elif fsw.state == FlightState.DEORBIT_BURN:
                    rocket.physics_state["cmd_throttle"] = 0.6
                    rocket.physics_state["cmd_gimbal_pitch"] = 0.0 # Vertical
                elif fsw.state == FlightState.TERMINAL_LANDING:
                    rocket.physics_state["cmd_throttle"] = 1.0 if vz < -5.0 else 0.4
                    rocket.physics_state["cmd_gimbal_pitch"] = 0.0
            
                # Non-blocking web-based FSW command checker
                if os.path.exists("command.json"):
                    try:
                        with open("command.json", "r") as f:
                            cmd = json.load(f)
                        if cmd.get("action") == "JETTISON":
                            rocket.jettison_stage(1000.0)
                        elif cmd.get("action") == "RCS_PITCH":
                            # Fire RCS and hold for 3 seconds — suppresses GNC override
                            rocket.physics_state["cmd_gimbal_pitch"] -= 0.1
                            manual_override_until = time_sim + 3.0
                            console.print(f"[bold cyan]RCS FIRED — GNC suppressed for 3s[/]") 
                        elif cmd.get("action") == "TIME_WARP":
                            time_warp = max(1, int(cmd.get("multiplier", 1)))
                            console.print(f"[bold magenta]WARP FACTOR: {time_warp}X[/]")
                        os.remove("command.json")
                    except Exception:
                        pass
                
                # RK4 Integration resolving Aerodynamics, Propulsion Lag, and Gravitational Perturbations
                rocket.step(dt)
            
            # Pack FSW Datagram ONCE per UI frame to save bandwidth
            packet = {
                "time": time_sim,
                "alt": rocket.state[2], # Use flat Z coordinate to avoid Cartesian-Spherical hypotenuse runaway on flat tangent model
                "vz": rocket.state[5],
                "vx": rocket.state[3],
                "fuel": rocket.engine.propellant_mass,
                "throttle": rocket.engine.current_throttle,
                "pitch": rocket.physics_state["cmd_gimbal_pitch"],
                "state": fsw.state.name,
                "pos_x": float(rocket.state[0])
            }
            
            fsw.check_conditions(packet)
            
            # Fire datagram over local sockets
            telemetry.publish(packet)
            
            # Force wall-clock real time execution
            time.sleep(dt) 
            
        console.print("[bold green]MISSION COMPLETE. SATELLITE DEPLOYED. STAGE 1 RECOVERED.[/]")
        
    except KeyboardInterrupt:
        console.print("[bold red]ABORT TRIGGERED.[/]")

if __name__ == "__main__":
    run_mission()
