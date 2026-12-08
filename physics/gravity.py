import numpy as np

EARTH_RADIUS_M = 6371000.0
EARTH_MU = 3.986004418e14  # Standard gravitational parameter (m^3/s^2)
G0 = 9.80665               # Standard gravity (m/s^2)


def inverse_square_gravity(pos_m: np.ndarray) -> np.ndarray:
    """Return gravitational acceleration vector (m/s^2) in Earth-centered coordinates."""
    r = float(np.linalg.norm(pos_m))
    if r <= 0.0:
        return np.zeros(3, dtype=float)
    return (-EARTH_MU / (r ** 3)) * pos_m
