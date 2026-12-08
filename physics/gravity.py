import numpy as np

EARTH_RADIUS_M = 6371000.0
EARTH_EQUATORIAL_RADIUS_M = 6378137.0
EARTH_MU = 3.986004418e14  # Standard gravitational parameter (m^3/s^2)
EARTH_J2 = 1.08262668e-3   # WGS-84 zonal harmonic J2
G0 = 9.80665               # Standard gravity (m/s^2)


def inverse_square_gravity(pos_m: np.ndarray) -> np.ndarray:
    """Return two-body gravitational acceleration vector (m/s^2) in ECI coordinates."""
    r = float(np.linalg.norm(pos_m))
    if r <= 0.0:
        return np.zeros(3, dtype=float)
    return (-EARTH_MU / (r ** 3)) * pos_m


def j2_perturbation(pos_m: np.ndarray) -> np.ndarray:
    """Return WGS-84 J2 oblateness acceleration perturbation (m/s^2) in ECI."""
    r = float(np.linalg.norm(pos_m))
    if r <= 0.0:
        return np.zeros(3, dtype=float)
    x, y, z = float(pos_m[0]), float(pos_m[1]), float(pos_m[2])
    z2_r2 = (z * z) / (r * r)
    factor = -1.5 * EARTH_J2 * EARTH_MU * (EARTH_EQUATORIAL_RADIUS_M ** 2) / (r ** 5)
    return np.array([
        factor * x * (1.0 - 5.0 * z2_r2),
        factor * y * (1.0 - 5.0 * z2_r2),
        factor * z * (3.0 - 5.0 * z2_r2),
    ], dtype=float)


def gravity_acceleration(pos_m: np.ndarray, include_j2: bool = True) -> np.ndarray:
    """Return total gravitational acceleration vector (two-body + optional J2)."""
    accel = inverse_square_gravity(pos_m)
    if include_j2:
        accel = accel + j2_perturbation(pos_m)
    return accel
