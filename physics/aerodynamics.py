import math
import numpy as np

# Representative slender launch-vehicle / missile drag polar across flight regimes
_MACH_GRID = np.array([0.0, 0.6, 0.85, 1.0, 1.15, 1.5, 2.0, 3.0, 5.0, 10.0], dtype=float)
_CD_GRID   = np.array([0.22, 0.23, 0.30, 0.52, 0.58, 0.44, 0.35, 0.28, 0.23, 0.20], dtype=float)

# Mid-latitude jet-stream wind shear profile: altitude (m) -> (east_m_s, north_m_s)
_WIND_ALT_M = np.array([0.0, 2000.0, 6000.0, 11500.0, 16000.0, 25000.0, 35000.0], dtype=float)
_WIND_EAST  = np.array([4.0,   10.0,   22.0,    38.0,    18.0,     4.0,     0.0], dtype=float)
_WIND_NORTH = np.array([1.0,    3.0,    6.0,    -8.0,    -4.0,     0.0,     0.0], dtype=float)

SUTTON_GRAVES_K_EARTH = 1.7415e-4


def drag_coefficient(mach: float) -> float:
    """Interpolate Mach-dependent drag coefficient Cd(M) including transonic rise."""
    return float(np.interp(max(0.0, mach), _MACH_GRID, _CD_GRID))


def dynamic_pressure(density_kg_m3: float, speed_m_s: float) -> float:
    """Compute dynamic pressure q = 0.5 * rho * v^2 (Pa)."""
    return 0.5 * density_kg_m3 * speed_m_s * speed_m_s


def wind_vector_en(altitude_m: float, enabled: bool = True) -> tuple[float, float]:
    """Return local (east_m_s, north_m_s) wind speed at altitude_m."""
    if not enabled or altitude_m > 35000.0:
        return 0.0, 0.0
    h = max(0.0, altitude_m)
    w_e = float(np.interp(h, _WIND_ALT_M, _WIND_EAST))
    w_n = float(np.interp(h, _WIND_ALT_M, _WIND_NORTH))
    return w_e, w_n


def sutton_graves_heating_kw_m2(density_kg_m3: float, speed_m_s: float,
                                nose_radius_m: float = 0.5) -> float:
    """Estimate convective stagnation-point heat flux (kW/m^2) via Sutton-Graves."""
    if density_kg_m3 <= 0.0 or speed_m_s <= 0.0 or nose_radius_m <= 0.0:
        return 0.0
    q_w_m2 = SUTTON_GRAVES_K_EARTH * math.sqrt(density_kg_m3 / nose_radius_m) * (speed_m_s ** 3)
    return q_w_m2 / 1000.0


def drag_force_vector(vel_rel_m_s: np.ndarray, density_kg_m3: float,
                      speed_of_sound_m_s: float, ref_area_m2: float) -> tuple[np.ndarray, float, float]:
    """Return (drag_force_N, dynamic_pressure_Pa, mach_number) from air-relative velocity."""
    speed = float(np.linalg.norm(vel_rel_m_s))
    if speed < 1e-6 or density_kg_m3 <= 0.0:
        return np.zeros(3, dtype=float), 0.0, 0.0

    mach = speed / speed_of_sound_m_s if speed_of_sound_m_s > 0.0 else 0.0
    q = dynamic_pressure(density_kg_m3, speed)
    cd = drag_coefficient(mach)
    drag_mag = q * cd * ref_area_m2
    drag_vec = (-drag_mag / speed) * vel_rel_m_s
    return drag_vec, q, mach
