import math
import numpy as np

EARTH_RADIUS_M = 6371000.0
EARTH_OMEGA_RAD_S = 7.2921150e-5


def geodetic_to_eci(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """Convert spherical launch site (lat, lon, alt) at t=0 to ECI Cartesian coordinates (m)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    r = EARTH_RADIUS_M + alt_m
    return np.array([
        r * math.cos(lat) * math.cos(lon),
        r * math.cos(lat) * math.sin(lon),
        r * math.sin(lat),
    ], dtype=float)


def eci_to_ecef(pos_eci: np.ndarray, t_s: float) -> np.ndarray:
    """Rotate ECI position vector into Earth-Centered Earth-Fixed (ECEF) frame at elapsed time t_s."""
    theta = EARTH_OMEGA_RAD_S * t_s
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        c * pos_eci[0] + s * pos_eci[1],
        -s * pos_eci[0] + c * pos_eci[1],
        pos_eci[2],
    ], dtype=float)


def ecef_to_latlon(pos_ecef: np.ndarray) -> tuple[float, float, float]:
    """Return (lat_deg, lon_deg, altitude_m) from ECEF Cartesian position."""
    r = float(np.linalg.norm(pos_ecef))
    if r <= 0.0:
        return 0.0, 0.0, 0.0
    lat = math.degrees(math.asin(max(-1.0, min(1.0, pos_ecef[2] / r))))
    lon = math.degrees(math.atan2(pos_ecef[1], pos_ecef[0]))
    return lat, lon, r - EARTH_RADIUS_M


def local_enu(pos_eci: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local (east, north, up) unit vectors at an ECI position."""
    up = pos_eci / np.linalg.norm(pos_eci)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    east = np.cross(z_axis, up)
    east_norm = float(np.linalg.norm(east))
    if east_norm < 1e-9:
        east = np.array([0.0, 1.0, 0.0], dtype=float)
    else:
        east = east / east_norm
    north = np.cross(up, east)
    return east, north, up


def earth_rotation_velocity(pos_eci: np.ndarray) -> np.ndarray:
    """Return inertial velocity (m/s) of a point co-rotating with Earth: omega x r."""
    omega_vec = np.array([0.0, 0.0, EARTH_OMEGA_RAD_S], dtype=float)
    return np.cross(omega_vec, pos_eci)
