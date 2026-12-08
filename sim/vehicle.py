import math
from dataclasses import dataclass
from typing import List

import numpy as np

from core.frames import (
    EARTH_RADIUS_M,
    earth_rotation_velocity,
    ecef_to_latlon,
    eci_to_ecef,
    geodetic_to_eci,
    local_enu,
)
from core.integrator import rk4_step
from physics.aerodynamics import (
    drag_force_vector,
    sutton_graves_heating_kw_m2,
    wind_vector_en,
)
from physics.atmosphere import SEA_LEVEL_PRESSURE_PA, sample_atmosphere
from physics.gravity import EARTH_MU, G0, gravity_acceleration


@dataclass
class Stage:
    name: str
    dry_mass_kg: float
    prop_mass_kg: float
    isp_sl_s: float
    isp_vac_s: float
    mdot_kg_s: float
    sep_delay_s: float = 0.0

    @property
    def burn_time_s(self) -> float:
        return self.prop_mass_kg / self.mdot_kg_s

    def thrust_n(self, ambient_pressure_pa: float) -> float:
        f_vac = self.mdot_kg_s * G0 * self.isp_vac_s
        f_sl = self.mdot_kg_s * G0 * self.isp_sl_s
        pressure_ratio = max(0.0, ambient_pressure_pa / SEA_LEVEL_PRESSURE_PA)
        return f_vac - (f_vac - f_sl) * pressure_ratio


@dataclass
class VehicleConfig:
    name: str
    mode: str  # "orbital" or "ballistic"
    payload_mass_kg: float
    ref_area_m2: float
    nose_radius_m: float
    stages: List[Stage]
    target_altitude_m: float = 180000.0
    ballistic_pitch_deg: float = 45.0
    default_lat_deg: float = 28.5729
    default_lon_deg: float = -80.6490
    default_azimuth_deg: float = 90.0

    @property
    def liftoff_mass_kg(self) -> float:
        return self.payload_mass_kg + sum(s.dry_mass_kg + s.prop_mass_kg for s in self.stages)


def get_vehicle_preset(name: str) -> VehicleConfig:
    if name == "ballistic":
        return VehicleConfig(
            name="ballistic",
            mode="ballistic",
            payload_mass_kg=300.0,
            ref_area_m2=math.pi * (0.4 ** 2),
            nose_radius_m=0.20,
            ballistic_pitch_deg=45.0,
            default_lat_deg=32.7459,   # Grand Prairie, TX
            default_lon_deg=-96.9978,
            default_azimuth_deg=90.0,
            stages=[
                Stage("Booster", dry_mass_kg=800.0, prop_mass_kg=2400.0,
                      isp_sl_s=245.0, isp_vac_s=270.0, mdot_kg_s=80.0),
            ],
        )

    return VehicleConfig(
        name="orbital",
        mode="orbital",
        payload_mass_kg=10000.0,
        ref_area_m2=math.pi * (1.85 ** 2),
        nose_radius_m=0.80,
        target_altitude_m=180000.0,
        default_lat_deg=28.5729,       # Cape Canaveral, FL
        default_lon_deg=-80.6490,
        default_azimuth_deg=90.0,
        stages=[
            Stage("Stage 1", dry_mass_kg=25000.0, prop_mass_kg=400000.0,
                  isp_sl_s=282.0, isp_vac_s=311.0, mdot_kg_s=2450.0, sep_delay_s=2.5),
            Stage("Stage 2", dry_mass_kg=4000.0, prop_mass_kg=100000.0,
                  isp_sl_s=280.0, isp_vac_s=348.0, mdot_kg_s=275.0, sep_delay_s=0.0),
        ],
    )


def _guidance_direction(cfg: VehicleConfig, t: float, alt_m: float,
                        pos_eci: np.ndarray, azimuth_deg: float) -> np.ndarray:
    east, north, up = local_enu(pos_eci)
    az = math.radians(azimuth_deg)
    horiz_hat = math.cos(az) * north + math.sin(az) * east

    if cfg.mode == "ballistic":
        if t < 2.0:
            elev_deg = 90.0
        elif t < 12.0:
            frac = (t - 2.0) / 10.0
            elev_deg = 90.0 - frac * (90.0 - cfg.ballistic_pitch_deg)
        else:
            elev_deg = cfg.ballistic_pitch_deg
    else:
        if alt_m < 500.0:
            elev_deg = 90.0
        else:
            frac = min(1.0, (alt_m - 500.0) / (cfg.target_altitude_m - 500.0))
            elev_deg = 90.0 * (1.0 - (frac ** 0.45))

    rad = math.radians(elev_deg)
    return math.sin(rad) * up + math.cos(rad) * horiz_hat


def _air_relative_velocity(pos_eci: np.ndarray, vel_eci: np.ndarray,
                           alt_m: float, rotating_earth: bool,
                           include_wind: bool) -> np.ndarray:
    v_atmo = earth_rotation_velocity(pos_eci) if rotating_earth else np.zeros(3, dtype=float)
    if include_wind and alt_m <= 35000.0:
        w_e, w_n = wind_vector_en(alt_m, enabled=True)
        east, north, _ = local_enu(pos_eci)
        v_atmo = v_atmo + w_e * east + w_n * north
    return vel_eci - v_atmo


def run_trajectory(
    cfg: VehicleConfig,
    dt: float = 0.2,
    max_time_s: float = 650.0,
    launch_lat_deg: float | None = None,
    launch_lon_deg: float | None = None,
    launch_azimuth_deg: float | None = None,
    include_j2: bool = True,
    rotating_earth: bool = True,
    include_wind: bool = True,
):
    lat0 = cfg.default_lat_deg if launch_lat_deg is None else launch_lat_deg
    lon0 = cfg.default_lon_deg if launch_lon_deg is None else launch_lon_deg
    az0 = cfg.default_azimuth_deg if launch_azimuth_deg is None else launch_azimuth_deg

    r0 = geodetic_to_eci(lat0, lon0, 0.0)
    r0_hat = r0 / np.linalg.norm(r0)
    v0 = earth_rotation_velocity(r0) if rotating_earth else np.zeros(3, dtype=float)
    state = np.array([r0[0], r0[1], r0[2], v0[0], v0[1], v0[2], cfg.liftoff_mass_kg], dtype=float)

    stage_idx = 0
    stage_timer = 0.0
    coast_timer = 0.0
    cutoff_reached = False

    records = []
    events = []
    t = 0.0

    while t <= max_time_s:
        pos = state[:3]
        vel = state[3:6]
        mass = float(state[6])

        r_mag = float(np.linalg.norm(pos))
        alt_m = r_mag - EARTH_RADIUS_M
        inertial_speed = float(np.linalg.norm(vel))

        pos_ecef = eci_to_ecef(pos, t) if rotating_earth else pos
        lat_deg, lon_deg, _ = ecef_to_latlon(pos_ecef)
        cos_ang = float(np.clip(np.dot(pos_ecef / np.linalg.norm(pos_ecef), r0_hat), -1.0, 1.0))
        downrange_m = EARTH_RADIUS_M * math.acos(cos_ang)

        atmo = sample_atmosphere(alt_m)
        vel_rel = _air_relative_velocity(pos, vel, alt_m, rotating_earth, include_wind)
        rel_speed = float(np.linalg.norm(vel_rel))

        drag_vec, q_pa, mach = drag_force_vector(
            vel_rel, atmo.density_kg_m3, atmo.speed_of_sound_m_s, cfg.ref_area_m2
        )
        heat_kw_m2 = sutton_graves_heating_kw_m2(
            atmo.density_kg_m3, rel_speed, cfg.nose_radius_m
        )

        if cfg.mode == "orbital" and not cutoff_reached and alt_m >= cfg.target_altitude_m:
            v_circ = math.sqrt(EARTH_MU / r_mag)
            if inertial_speed >= v_circ:
                cutoff_reached = True
                events.append((t, "SECO (Orbit)", downrange_m / 1000.0, alt_m / 1000.0))

        firing = (not cutoff_reached) and (stage_idx < len(cfg.stages)) and (coast_timer <= 0.0)
        thrust_n = 0.0
        if firing:
            thrust_n = cfg.stages[stage_idx].thrust_n(atmo.pressure_pa)
            t_dir = _guidance_direction(cfg, t, alt_m, pos, az0)
            thrust_vec = thrust_n * t_dir
        else:
            thrust_vec = np.zeros(3, dtype=float)

        non_grav_accel = (thrust_vec + drag_vec) / max(mass, 1.0)
        g_load = float(np.linalg.norm(non_grav_accel) / G0)

        records.append({
            "time_s": round(t, 3),
            "lat_deg": round(lat_deg, 5),
            "lon_deg": round(lon_deg, 5),
            "altitude_m": alt_m,
            "downrange_m": downrange_m,
            "speed_m_s": inertial_speed,
            "air_speed_m_s": rel_speed,
            "mach": mach,
            "q_pa": q_pa,
            "heat_flux_kw_m2": heat_kw_m2,
            "g_load": g_load,
            "mass_kg": mass,
            "thrust_n": thrust_n,
            "stage": stage_idx + 1 if stage_idx < len(cfg.stages) else 0,
        })

        if t > 5.0 and alt_m <= 0.0:
            events.append((t, "Impact", downrange_m / 1000.0, 0.0))
            break

        if cfg.mode == "orbital" and cutoff_reached and t >= (events[-1][0] + 60.0):
            break

        active_stage = cfg.stages[stage_idx] if firing else None

        def deriv_fn(cur_t: float, s: np.ndarray) -> np.ndarray:
            p = s[:3]
            v = s[3:6]
            m = max(float(s[6]), 1.0)
            h = float(np.linalg.norm(p)) - EARTH_RADIUS_M
            a_state = sample_atmosphere(h)
            a_grav = gravity_acceleration(p, include_j2=include_j2)
            v_rel = _air_relative_velocity(p, v, h, rotating_earth, include_wind)
            f_drag, _, _ = drag_force_vector(
                v_rel, a_state.density_kg_m3, a_state.speed_of_sound_m_s, cfg.ref_area_m2
            )

            if active_stage is not None:
                f_t = active_stage.thrust_n(a_state.pressure_pa)
                u_t = _guidance_direction(cfg, cur_t, h, p, az0)
                a_thrust = (f_t / m) * u_t
                dm_dt = -active_stage.mdot_kg_s
            else:
                a_thrust = np.zeros(3, dtype=float)
                dm_dt = 0.0

            accel = a_grav + a_thrust + (f_drag / m)
            return np.array([v[0], v[1], v[2], accel[0], accel[1], accel[2], dm_dt], dtype=float)

        state = rk4_step(deriv_fn, t, state, dt)
        t += dt

        if coast_timer > 0.0:
            coast_timer = max(0.0, coast_timer - dt)
        elif firing:
            stage_timer += dt
            if stage_timer >= cfg.stages[stage_idx].burn_time_s:
                done_stage = cfg.stages[stage_idx]
                state[6] -= done_stage.dry_mass_kg
                pos_now = state[:3]
                ecef_now = eci_to_ecef(pos_now, t) if rotating_earth else pos_now
                r_now = float(np.linalg.norm(ecef_now))
                dr_now = EARTH_RADIUS_M * math.acos(
                    float(np.clip(np.dot(ecef_now / r_now, r0_hat), -1.0, 1.0))
                )
                events.append((t, f"{done_stage.name} MECO/Sep", dr_now / 1000.0, (r_now - EARTH_RADIUS_M) / 1000.0))
                stage_idx += 1
                stage_timer = 0.0
                coast_timer = done_stage.sep_delay_s

    return records, events
