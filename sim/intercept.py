import math
from dataclasses import dataclass

import numpy as np

from core.frames import (
    EARTH_RADIUS_M,
    earth_rotation_velocity,
    eci_to_ecef,
    geodetic_to_eci,
    local_enu,
)
from core.integrator import rk4_step
from guidance.pronav import closest_point_of_approach, pronav_command
from physics.aerodynamics import (
    drag_force_vector,
    sutton_graves_heating_kw_m2,
    wind_vector_en,
)
from physics.atmosphere import SEA_LEVEL_PRESSURE_PA, sample_atmosphere
from physics.gravity import G0, gravity_acceleration


@dataclass
class InterceptConfig:
    battery_lat_deg: float = 32.7459   # Grand Prairie, TX
    battery_lon_deg: float = -96.9978
    # Incoming ballistic target initial state relative to defense battery
    target_range_km: float = 110.0
    target_alt_km: float = 52.0
    target_speed_m_s: float = 1850.0
    target_fpa_deg: float = -8.0
    target_mass_kg: float = 1200.0
    target_ref_area_m2: float = math.pi * (0.35 ** 2)
    # High-acceleration solid-rocket interceptor + Kill Vehicle (KV)
    kv_mass_kg: float = 150.0
    booster_dry_mass_kg: float = 150.0
    booster_prop_mass_kg: float = 600.0
    isp_sl_s: float = 250.0
    isp_vac_s: float = 275.0
    mdot_kg_s: float = 24.0
    interceptor_ref_area_m2: float = math.pi * (0.22 ** 2)
    interceptor_nose_radius_m: float = 0.12
    launch_pitch_deg: float = 52.0
    guidance_start_s: float = 2.5
    # ProNav & target maneuver parameters
    nav_gain: float = 4.0
    max_lat_g: float = 25.0
    evasive_g: float = 0.0

    @property
    def liftoff_mass_kg(self) -> float:
        return self.kv_mass_kg + self.booster_dry_mass_kg + self.booster_prop_mass_kg

    @property
    def burn_time_s(self) -> float:
        return self.booster_prop_mass_kg / self.mdot_kg_s

    def thrust_n(self, ambient_pressure_pa: float) -> float:
        f_vac = self.mdot_kg_s * G0 * self.isp_vac_s
        f_sl = self.mdot_kg_s * G0 * self.isp_sl_s
        ratio = max(0.0, ambient_pressure_pa / SEA_LEVEL_PRESSURE_PA)
        return f_vac - (f_vac - f_sl) * ratio


def _air_rel_vel(pos_eci: np.ndarray, vel_eci: np.ndarray, alt_m: float,
                 rotating_earth: bool, include_wind: bool) -> np.ndarray:
    v_atmo = earth_rotation_velocity(pos_eci) if rotating_earth else np.zeros(3, dtype=float)
    if include_wind and alt_m <= 35000.0:
        w_e, w_n = wind_vector_en(alt_m, enabled=True)
        east, north, _ = local_enu(pos_eci)
        v_atmo = v_atmo + w_e * east + w_n * north
    return vel_eci - v_atmo


def _signed_downrange_m(pos_ecef: np.ndarray, p_bat: np.ndarray,
                        r_bat_hat: np.ndarray, east_bat: np.ndarray) -> float:
    r_mag = float(np.linalg.norm(pos_ecef))
    if r_mag <= 0.0:
        return 0.0
    cos_ang = float(np.clip(np.dot(pos_ecef / r_mag, r_bat_hat), -1.0, 1.0))
    sign = 1.0 if float(np.dot(pos_ecef - p_bat, east_bat)) >= 0.0 else -1.0
    return sign * EARTH_RADIUS_M * math.acos(cos_ang)


def run_intercept_engagement(
    cfg: InterceptConfig,
    max_time_s: float = 120.0,
    include_j2: bool = True,
    rotating_earth: bool = True,
    include_wind: bool = True,
):
    p_bat = geodetic_to_eci(cfg.battery_lat_deg, cfg.battery_lon_deg, 0.0)
    east_bat, north_bat, up_bat = local_enu(p_bat)
    r_bat_hat = up_bat

    # Interceptor initial state on pad
    v_m0 = earth_rotation_velocity(p_bat) if rotating_earth else np.zeros(3, dtype=float)

    # Incoming ballistic target starting East of the battery
    theta_t = (cfg.target_range_km * 1000.0) / EARTH_RADIUS_M
    r_t_hat = math.cos(theta_t) * up_bat + math.sin(theta_t) * east_bat
    p_t0 = (EARTH_RADIUS_M + cfg.target_alt_km * 1000.0) * r_t_hat
    t_east, _, t_up = local_enu(p_t0)
    fpa_rad = math.radians(cfg.target_fpa_deg)
    v_t_rel0 = cfg.target_speed_m_s * (math.cos(fpa_rad) * (-t_east) + math.sin(fpa_rad) * t_up)
    v_t0 = v_t_rel0 + (earth_rotation_velocity(p_t0) if rotating_earth else np.zeros(3, dtype=float))

    # Coupled 13-state vector: [p_m(3), v_m(3), mass_m(1), p_t(3), v_t(3)]
    state = np.concatenate([p_m0 := p_bat, v_m0, np.array([cfg.liftoff_mass_kg]), p_t0, v_t0]).astype(float)

    burn_time = cfg.burn_time_s
    booster_separated = False
    max_lat_accel = cfg.max_lat_g * G0
    launch_rad = math.radians(cfg.launch_pitch_deg)
    launch_dir_init = math.sin(launch_rad) * up_bat + math.cos(launch_rad) * east_bat

    records = []
    t = 0.0
    last_record_t = -1.0
    miss_distance_m = float("inf")
    intercept_time_s = 0.0
    intercept_alt_m = 0.0
    intercept_dr_m = 0.0
    closing_at_cpa = 0.0
    outcome = "TIMEOUT"

    def eval_forces(cur_t: float, s: np.ndarray):
        pm = s[0:3]
        vm = s[3:6]
        mm = max(float(s[6]), cfg.kv_mass_kg)
        pt = s[7:10]
        vt = s[10:13]

        hm = float(np.linalg.norm(pm)) - EARTH_RADIUS_M
        ht = float(np.linalg.norm(pt)) - EARTH_RADIUS_M

        atmo_m = sample_atmosphere(hm)
        atmo_t = sample_atmosphere(ht)

        gm = gravity_acceleration(pm, include_j2=include_j2)
        gt = gravity_acceleration(pt, include_j2=include_j2)

        vm_rel = _air_rel_vel(pm, vm, hm, rotating_earth, include_wind)
        vt_rel = _air_rel_vel(pt, vt, ht, rotating_earth, include_wind)

        f_drag_m, q_m, mach_m = drag_force_vector(
            vm_rel, atmo_m.density_kg_m3, atmo_m.speed_of_sound_m_s, cfg.interceptor_ref_area_m2
        )
        f_drag_t, _, mach_t = drag_force_vector(
            vt_rel, atmo_t.density_kg_m3, atmo_t.speed_of_sound_m_s, cfg.target_ref_area_m2
        )

        # Target non-gravitational acceleration (drag + optional sinusoidal weave)
        a_evade = np.zeros(3, dtype=float)
        if cfg.evasive_g > 0.0:
            _, _, t_u = local_enu(pt)
            a_evade = (cfg.evasive_g * G0 * math.sin(0.8 * cur_t)) * north_bat
            # Keep weave orthogonal to local vertical for realistic cross-range jink
            a_evade = a_evade - float(np.dot(a_evade, t_u)) * t_u
        a_t_nongrav = (f_drag_t / cfg.target_mass_kg) + a_evade

        # Interceptor axial thrust
        burning = cur_t < burn_time
        if burning:
            f_thrust = cfg.thrust_n(atmo_m.pressure_pa)
            vm_rel_norm = float(np.linalg.norm(vm_rel))
            if cur_t < cfg.guidance_start_s or vm_rel_norm < 50.0:
                u_thrust = launch_dir_init
            else:
                u_thrust = vm_rel / vm_rel_norm
            a_thrust = (f_thrust / mm) * u_thrust
            dm_dt = -cfg.mdot_kg_s
        else:
            a_thrust = np.zeros(3, dtype=float)
            dm_dt = 0.0

        # 3D Augmented ProNav lateral acceleration
        a_pn, rng_m, v_c, los_rate = pronav_command(
            pm, vm, pt, vt, accel_t=a_t_nongrav,
            nav_gain=cfg.nav_gain, max_accel_m_s2=max_lat_accel
        )
        if cur_t < cfg.guidance_start_s:
            a_lat = np.zeros(3, dtype=float)
        else:
            vm_rel_norm = float(np.linalg.norm(vm_rel))
            if vm_rel_norm > 1.0:
                v_hat = vm_rel / vm_rel_norm
                a_lat = a_pn - float(np.dot(a_pn, v_hat)) * v_hat
            else:
                a_lat = a_pn
            a_lat_mag = float(np.linalg.norm(a_lat))
            if a_lat_mag > max_lat_accel:
                a_lat = a_lat * (max_lat_accel / a_lat_mag)

        a_m_nongrav = a_thrust + a_lat + (f_drag_m / mm)
        a_m = gm + a_m_nongrav
        a_t = gt + a_t_nongrav

        return {
            "deriv": np.concatenate([vm, a_m, np.array([dm_dt]), vt, a_t]),
            "hm": hm,
            "ht": ht,
            "q_m": q_m,
            "mach_m": mach_m,
            "mach_t": mach_t,
            "rel_speed_m": float(np.linalg.norm(vm_rel)),
            "atmo_m_rho": atmo_m.density_kg_m3,
            "g_load": float(np.linalg.norm(a_m_nongrav) / G0),
            "cmd_g": float(np.linalg.norm(a_lat) / G0),
            "range_m": rng_m,
            "closing_vel": v_c,
            "los_rate_deg_s": math.degrees(los_rate),
        }

    def append_record(cur_t: float, s: np.ndarray, info: dict):
        pm_ecef = eci_to_ecef(s[0:3], cur_t) if rotating_earth else s[0:3]
        pt_ecef = eci_to_ecef(s[7:10], cur_t) if rotating_earth else s[7:10]
        dr_m = _signed_downrange_m(pm_ecef, p_bat, r_bat_hat, east_bat)
        dr_t = _signed_downrange_m(pt_ecef, p_bat, r_bat_hat, east_bat)
        heat_kw = sutton_graves_heating_kw_m2(
            info["atmo_m_rho"], info["rel_speed_m"], cfg.interceptor_nose_radius_m
        )
        records.append({
            "time_s": round(cur_t, 4),
            "altitude_m": info["hm"],
            "downrange_m": dr_m,
            "target_alt_m": info["ht"],
            "target_downrange_m": dr_t,
            "range_m": info["range_m"],
            "closing_vel_m_s": info["closing_vel"],
            "los_rate_deg_s": info["los_rate_deg_s"],
            "cmd_g": info["cmd_g"],
            "g_load": info["g_load"],
            "mach": info["mach_m"],
            "target_mach": info["mach_t"],
            "q_pa": info["q_m"],
            "heat_flux_kw_m2": heat_kw,
            "mass_kg": float(s[6]),
        })

    while t <= max_time_s:
        info = eval_forces(t, state)
        rng = info["range_m"]

        if rng < miss_distance_m:
            miss_distance_m = rng

        if t - last_record_t >= 0.05 - 1e-9 or rng < 200.0:
            append_record(t, state, info)
            last_record_t = t

        if t > 3.0 and info["hm"] <= 0.0:
            outcome = "INTERCEPTOR_GROUND_IMPACT"
            break
        if t > 3.0 and info["ht"] <= 0.0:
            outcome = "TARGET_IMPACT"
            break

        # Adaptive terminal timestep: 20 Hz -> 200 Hz -> 1,000 Hz
        if rng > 4000.0:
            step_dt = 0.05
        elif rng > 400.0:
            step_dt = 0.005
        else:
            step_dt = 0.001

        prev_state = state.copy()
        prev_t = t
        prev_closing = info["closing_vel"]

        state = rk4_step(lambda ct, st: eval_forces(ct, st)["deriv"], t, state, step_dt)
        t += step_dt

        if (not booster_separated) and t >= burn_time:
            state[6] = max(cfg.kv_mass_kg, state[6] - cfg.booster_dry_mass_kg)
            booster_separated = True

        # Detect Closest Point of Approach (closing velocity flips + -> -)
        r_after = state[7:10] - state[0:3]
        v_after = state[10:13] - state[3:6]
        rng_after = float(np.linalg.norm(r_after))
        closing_after = -float(np.dot(v_after, r_after / max(rng_after, 1e-9)))

        if prev_closing > 0.0 and closing_after <= 0.0 and rng_after < 5000.0:
            t_off, cpa_miss = closest_point_of_approach(
                prev_state[0:3], prev_state[3:6], prev_state[7:10], prev_state[10:13], step_dt
            )
            intercept_time_s = prev_t + t_off
            miss_distance_m = min(miss_distance_m, cpa_miss)
            closing_at_cpa = prev_closing

            cpa_state = prev_state.copy()
            cpa_state[0:3] = prev_state[0:3] + prev_state[3:6] * t_off
            cpa_state[7:10] = prev_state[7:10] + prev_state[10:13] * t_off
            cpa_info = eval_forces(intercept_time_s, cpa_state)
            cpa_info["range_m"] = miss_distance_m
            cpa_info["closing_vel"] = prev_closing
            append_record(intercept_time_s, cpa_state, cpa_info)

            intercept_alt_m = cpa_info["hm"]
            pm_ecef = eci_to_ecef(cpa_state[0:3], intercept_time_s) if rotating_earth else cpa_state[0:3]
            intercept_dr_m = _signed_downrange_m(pm_ecef, p_bat, r_bat_hat, east_bat)
            outcome = "HIT_TO_KILL" if miss_distance_m <= 5.0 else "MISS"
            break

    summary = {
        "outcome": outcome,
        "miss_distance_m": miss_distance_m,
        "intercept_time_s": intercept_time_s if outcome in ("HIT_TO_KILL", "MISS") else t,
        "intercept_alt_km": intercept_alt_m / 1000.0,
        "intercept_downrange_km": intercept_dr_m / 1000.0,
        "closing_vel_m_s": closing_at_cpa,
        "nav_gain": cfg.nav_gain,
        "max_lat_g": cfg.max_lat_g,
        "evasive_g": cfg.evasive_g,
        "peak_cmd_g": max(r["cmd_g"] for r in records),
        "peak_total_g": max(r["g_load"] for r in records),
        "peak_mach": max(r["mach"] for r in records),
    }
    return records, summary
