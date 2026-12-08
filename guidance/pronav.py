import numpy as np


def pronav_command(
    pos_m: np.ndarray,
    vel_m: np.ndarray,
    pos_t: np.ndarray,
    vel_t: np.ndarray,
    accel_t: np.ndarray | None = None,
    nav_gain: float = 4.0,
    max_accel_m_s2: float = 245.16625,
) -> tuple[np.ndarray, float, float, float]:
    """
    Compute 3D Augmented Proportional Navigation (APN) commanded acceleration.

    Returns:
        (accel_cmd_m_s2, range_m, closing_vel_m_s, los_rate_rad_s)
    """
    r_rel = pos_t - pos_m
    v_rel = vel_t - vel_m

    range_m = float(np.linalg.norm(r_rel))
    if range_m < 1e-6:
        return np.zeros(3, dtype=float), 0.0, 0.0, 0.0

    u_los = r_rel / range_m
    closing_vel = -float(np.dot(v_rel, u_los))
    omega_los = np.cross(r_rel, v_rel) / (range_m * range_m)
    los_rate = float(np.linalg.norm(omega_los))

    if closing_vel <= 0.0:
        return np.zeros(3, dtype=float), range_m, closing_vel, los_rate

    # True 3D ProNav term perpendicular to Line of Sight
    a_cmd = nav_gain * closing_vel * np.cross(omega_los, u_los)

    # Augmented ProNav feed-forward term for target non-gravitational acceleration
    if accel_t is not None:
        a_t_perp = accel_t - float(np.dot(accel_t, u_los)) * u_los
        a_cmd = a_cmd + 0.5 * nav_gain * a_t_perp

    # Saturate to physical aerodynamic / DACS lateral acceleration limit
    cmd_mag = float(np.linalg.norm(a_cmd))
    if cmd_mag > max_accel_m_s2 and cmd_mag > 0.0:
        a_cmd = a_cmd * (max_accel_m_s2 / cmd_mag)

    return a_cmd, range_m, closing_vel, los_rate


def closest_point_of_approach(
    pos_m: np.ndarray,
    vel_m: np.ndarray,
    pos_t: np.ndarray,
    vel_t: np.ndarray,
    dt: float,
) -> tuple[float, float]:
    """Analytically solve exact CPA time offset and miss distance within [0, dt]."""
    r0 = pos_t - pos_m
    v0 = vel_t - vel_m
    v0_sq = float(np.dot(v0, v0))
    if v0_sq < 1e-12:
        return 0.0, float(np.linalg.norm(r0))

    t_cpa = -float(np.dot(r0, v0)) / v0_sq
    t_cpa = max(0.0, min(dt, t_cpa))
    miss_m = float(np.linalg.norm(r0 + v0 * t_cpa))
    return t_cpa, miss_m
