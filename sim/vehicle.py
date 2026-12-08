import math
from dataclasses import dataclass
from typing import List

import numpy as np

from core.integrator import rk4_step
from physics.aerodynamics import drag_force_vector
from physics.atmosphere import SEA_LEVEL_PRESSURE_PA, sample_atmosphere
from physics.gravity import EARTH_MU, EARTH_RADIUS_M, G0, inverse_square_gravity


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
    stages: List[Stage]
    target_altitude_m: float = 180000.0
    ballistic_pitch_deg: float = 45.0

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
            ballistic_pitch_deg=45.0,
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
        target_altitude_m=180000.0,
        stages=[
            Stage("Stage 1", dry_mass_kg=25000.0, prop_mass_kg=400000.0,
                  isp_sl_s=282.0, isp_vac_s=311.0, mdot_kg_s=2450.0, sep_delay_s=2.5),
            Stage("Stage 2", dry_mass_kg=4000.0, prop_mass_kg=100000.0,
                  isp_sl_s=280.0, isp_vac_s=348.0, mdot_kg_s=275.0, sep_delay_s=0.0),
        ],
    )


def _local_frame(pos_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_hat = pos_m / np.linalg.norm(pos_m)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    east = np.cross(z_axis, r_hat)
    east_norm = np.linalg.norm(east)
    e_hat = east / east_norm if east_norm > 1e-9 else np.array([0.0, 1.0, 0.0])
    return r_hat, e_hat


def _guidance_direction(cfg: VehicleConfig, t: float, alt_m: float,
                        pos_m: np.ndarray) -> np.ndarray:
    r_hat, e_hat = _local_frame(pos_m)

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
    return math.sin(rad) * r_hat + math.cos(rad) * e_hat


def run_trajectory(cfg: VehicleConfig, dt: float = 0.2, max_time_s: float = 650.0):
    r0 = np.array([EARTH_RADIUS_M, 0.0, 0.0], dtype=float)
    r0_hat = r0 / EARTH_RADIUS_M
    state = np.array([r0[0], r0[1], r0[2], 0.0, 0.0, 0.0, cfg.liftoff_mass_kg], dtype=float)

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
        speed = float(np.linalg.norm(vel))

        cos_ang = float(np.clip(np.dot(pos / r_mag, r0_hat), -1.0, 1.0))
        downrange_m = EARTH_RADIUS_M * math.acos(cos_ang)

        atmo = sample_atmosphere(alt_m)
        drag_vec, q_pa, mach = drag_force_vector(vel, atmo.density_kg_m3,
                                                 atmo.speed_of_sound_m_s, cfg.ref_area_m2)

        # Orbital insertion cutoff check
        if cfg.mode == "orbital" and not cutoff_reached and alt_m >= cfg.target_altitude_m:
            v_circ = math.sqrt(EARTH_MU / r_mag)
            if speed >= v_circ:
                cutoff_reached = True
                events.append((t, "SECO (Orbit)", downrange_m / 1000.0, alt_m / 1000.0))

        firing = (not cutoff_reached) and (stage_idx < len(cfg.stages)) and (coast_timer <= 0.0)
        thrust_n = 0.0
        if firing:
            thrust_n = cfg.stages[stage_idx].thrust_n(atmo.pressure_pa)
            t_dir = _guidance_direction(cfg, t, alt_m, pos)
            thrust_vec = thrust_n * t_dir
        else:
            thrust_vec = np.zeros(3, dtype=float)

        non_grav_accel = (thrust_vec + drag_vec) / max(mass, 1.0)
        g_load = float(np.linalg.norm(non_grav_accel) / G0)

        records.append({
            "time_s": round(t, 3),
            "altitude_m": alt_m,
            "downrange_m": downrange_m,
            "speed_m_s": speed,
            "mach": mach,
            "q_pa": q_pa,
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
            a_grav = inverse_square_gravity(p)
            f_drag, _, _ = drag_force_vector(v, a_state.density_kg_m3,
                                             a_state.speed_of_sound_m_s, cfg.ref_area_m2)

            if active_stage is not None:
                f_t = active_stage.thrust_n(a_state.pressure_pa)
                u_t = _guidance_direction(cfg, cur_t, h, p)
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
                r_now = float(np.linalg.norm(pos_now))
                dr_now = EARTH_RADIUS_M * math.acos(
                    float(np.clip(np.dot(pos_now / r_now, r0_hat), -1.0, 1.0))
                )
                events.append((t, f"{done_stage.name} MECO/Sep", dr_now / 1000.0, (r_now - EARTH_RADIUS_M) / 1000.0))
                stage_idx += 1
                stage_timer = 0.0
                coast_timer = done_stage.sep_delay_s

    return records, events
