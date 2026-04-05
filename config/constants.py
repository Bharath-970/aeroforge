"""
Physical and mission constants.
All units SI unless noted.
"""

# Earth
EARTH_RADIUS_M = 6_371_000.0        # m
EARTH_MU = 3.986004418e14           # m^3/s^2  (gravitational parameter)
EARTH_J2 = 1.08263e-3               # J2 perturbation coefficient
EARTH_ROT_RATE = 7.2921150e-5       # rad/s

# Atmosphere (exponential model, valid 0-86 km)
SEA_LEVEL_DENSITY = 1.225           # kg/m^3
SCALE_HEIGHT = 8_500.0              # m

# Standard gravity
G0 = 9.80665                        # m/s^2

# Control loop
CONTROL_DT = 0.05                   # s  (20 Hz — suitable for real embedded loop)

# Rocket defaults (can override per mission)
ROCKET_DRY_MASS = 500.0             # kg
ROCKET_FUEL_MASS = 1_500.0          # kg
ROCKET_MAX_THRUST = 30_000.0        # N
ROCKET_SPECIFIC_IMPULSE = 280.0     # s  (kerosene/LOX equivalent)
ROCKET_DRAG_COEFF = 0.3
ROCKET_CROSS_SECTION = 1.0          # m^2

# Landing constraints
LANDING_MAX_VELOCITY = 0.5          # m/s  (touchdown speed limit)
LANDING_MAX_TILT = 5.0              # degrees

# Satellite / orbit
TARGET_ORBIT_ALTITUDE = 400_000.0   # m  (LEO, ISS-like)
COLLISION_WARNING_DISTANCE = 1_000.0  # m  (1 km — standard CDM threshold)
AVOIDANCE_DELTA_V = 1.0             # m/s  (minimum maneuver)

# Space-Track API
SPACETRACK_BASE_URL = "https://www.space-track.org"
SPACETRACK_LOGIN_URL = f"{SPACETRACK_BASE_URL}/ajaxauth/login"
SPACETRACK_QUERY_URL = f"{SPACETRACK_BASE_URL}/basicspacedata/query"
