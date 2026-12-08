import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.ccsds_stream import compute_crc16
from core.frames import earth_rotation_velocity, ecef_to_latlon, eci_to_ecef, geodetic_to_eci
from core.integrator import rk4_step
from guidance.pronav import pronav_command
from physics.aerodynamics import drag_coefficient, wind_vector_en
from physics.atmosphere import sample_atmosphere
from physics.gravity import (
    EARTH_MU,
    EARTH_RADIUS_M,
    G0,
    inverse_square_gravity,
    j2_perturbation,
)
from sim.intercept import InterceptConfig, run_intercept_engagement


def main():
    failures = 0

    sl = sample_atmosphere(0.0)
    if abs(sl.density_kg_m3 - 1.225) < 0.002 and abs(sl.speed_of_sound_m_s - 340.29) < 0.1:
        print("[PASS] ISA 1976 sea-level density & speed of sound")
    else:
        print(f"[FAIL] ISA sea-level mismatch: {sl}")
        failures += 1

    w_e_jet, _ = wind_vector_en(11500.0, enabled=True)
    if drag_coefficient(1.15) > drag_coefficient(0.6) and w_e_jet > 30.0:
        print("[PASS] Transonic drag peak & jet-stream wind shear verified")
    else:
        print("[FAIL] Aero/wind check failed")
        failures += 1

    a_j2_eq = j2_perturbation(np.array([EARTH_RADIUS_M, 0.0, 0.0]))
    a_j2_pole = j2_perturbation(np.array([0.0, 0.0, EARTH_RADIUS_M]))
    if a_j2_eq[0] < -0.01 and a_j2_pole[2] > 0.02:
        print(f"[PASS] WGS-84 J2 oblateness (eq={a_j2_eq[0]:.4f} m/s^2, pole=+{a_j2_pole[2]:.4f} m/s^2)")
    else:
        print(f"[FAIL] J2 perturbation unexpected: eq={a_j2_eq}, pole={a_j2_pole}")
        failures += 1

    r_eq = geodetic_to_eci(0.0, 0.0, 0.0)
    v_rot = float(np.linalg.norm(earth_rotation_velocity(r_eq)))
    ecef_0 = eci_to_ecef(geodetic_to_eci(32.7459, -96.9978, 0.0), 0.0)
    lat_rt, lon_rt, _ = ecef_to_latlon(ecef_0)
    if 460.0 < v_rot < 468.0 and abs(lat_rt - 32.7459) < 1e-4 and abs(lon_rt - (-96.9978)) < 1e-4:
        print(f"[PASS] Rotating Earth velocity ({v_rot:.1f} m/s @ eq) & ECI/ECEF coordinates")
    else:
        print(f"[FAIL] Rotating frame check failed: v_rot={v_rot}, lat={lat_rt}, lon={lon_rt}")
        failures += 1

    if compute_crc16(b"123456789") == 0x29B1:
        print("[PASS] CCSDS CRC-16 vector (0x29B1) matches sat-telemetry-link")
    else:
        print("[FAIL] CRC-16 mismatch")
        failures += 1

    r0 = EARTH_RADIUS_M + 400000.0
    v0 = math.sqrt(EARTH_MU / r0)
    period = 2.0 * math.pi * math.sqrt((r0 ** 3) / EARTH_MU)
    state = np.array([r0, 0.0, 0.0, 0.0, v0, 0.0], dtype=float)

    def orbit_deriv(_, s):
        a = inverse_square_gravity(s[:3])
        return np.array([s[3], s[4], s[5], a[0], a[1], a[2]], dtype=float)

    e0 = 0.5 * (v0 ** 2) - EARTH_MU / r0
    for _ in range(int(round(period))):
        state = rk4_step(orbit_deriv, 0.0, state, 1.0)

    e_end = 0.5 * (float(np.linalg.norm(state[3:6])) ** 2) - EARTH_MU / float(np.linalg.norm(state[:3]))
    rel_err = abs((e_end - e0) / e0)
    if rel_err < 1e-6:
        print(f"[PASS] RK4 1-orbit energy conservation (rel_err={rel_err:.2e})")
    else:
        print(f"[FAIL] RK4 energy drift too high: {rel_err:.2e}")
        failures += 1

    a_cmd, rng, vc, _ = pronav_command(
        pos_m=np.array([0.0, 0.0, 0.0]),
        vel_m=np.array([1000.0, 0.0, 0.0]),
        pos_t=np.array([10000.0, 0.0, 0.0]),
        vel_t=np.array([-1000.0, 500.0, 0.0]),
        nav_gain=4.0,
        max_accel_m_s2=25.0 * G0,
    )
    if a_cmd[1] > 0.0 and abs(float(np.linalg.norm(a_cmd)) - 25.0 * G0) < 1e-6 and vc == 2000.0:
        print(f"[PASS] 3D ProNav steering sign (+Y) & 25g saturation verified (Vc={vc:.0f} m/s)")
    else:
        print(f"[FAIL] ProNav unit check unexpected: a_cmd={a_cmd}, vc={vc}")
        failures += 1

    _, summary = run_intercept_engagement(InterceptConfig())
    if summary["outcome"] == "HIT_TO_KILL" and summary["miss_distance_m"] < 2.0:
        print(
            f"[PASS] 3D ProNav Hit-to-Kill verified "
            f"(miss={summary['miss_distance_m']:.3f} m @ alt {summary['intercept_alt_km']:.1f} km)"
        )
    else:
        print(f"[FAIL] Intercept missed: {summary}")
        failures += 1

    print(f"\nPhysics & GNC Verification: {8 - failures}/8 checks passed.")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
