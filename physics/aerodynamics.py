import numpy as np

# Representative slender launch-vehicle / missile drag polar across flight regimes
_MACH_GRID = np.array([0.0, 0.6, 0.85, 1.0, 1.15, 1.5, 2.0, 3.0, 5.0, 10.0], dtype=float)
_CD_GRID   = np.array([0.22, 0.23, 0.30, 0.52, 0.58, 0.44, 0.35, 0.28, 0.23, 0.20], dtype=float)


def drag_coefficient(mach: float) -> float:
    """Interpolate Mach-dependent drag coefficient Cd(M) including transonic rise."""
    return float(np.interp(max(0.0, mach), _MACH_GRID, _CD_GRID))


def dynamic_pressure(density_kg_m3: float, speed_m_s: float) -> float:
    """Compute dynamic pressure q = 0.5 * rho * v^2 (Pa)."""
    return 0.5 * density_kg_m3 * speed_m_s * speed_m_s


def drag_force_vector(vel_m_s: np.ndarray, density_kg_m3: float,
                      speed_of_sound_m_s: float, ref_area_m2: float) -> tuple[np.ndarray, float, float]:
    """Return (drag_force_N, dynamic_pressure_Pa, mach_number)."""
    speed = float(np.linalg.norm(vel_m_s))
    if speed < 1e-6 or density_kg_m3 <= 0.0:
        return np.zeros(3, dtype=float), 0.0, 0.0

    mach = speed / speed_of_sound_m_s if speed_of_sound_m_s > 0.0 else 0.0
    q = dynamic_pressure(density_kg_m3, speed)
    cd = drag_coefficient(mach)
    drag_mag = q * cd * ref_area_m2
    drag_vec = (-drag_mag / speed) * vel_m_s
    return drag_vec, q, mach
