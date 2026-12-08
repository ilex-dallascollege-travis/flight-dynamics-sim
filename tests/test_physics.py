import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.integrator import rk4_step
from physics.aerodynamics import drag_coefficient
from physics.atmosphere import sample_atmosphere
from physics.gravity import EARTH_MU, EARTH_RADIUS_M, G0, inverse_square_gravity


def main():
    failures = 0

    # Test 1: ISA 1976 sea level check
    sl = sample_atmosphere(0.0)
    if abs(sl.density_kg_m3 - 1.225) < 0.002 and abs(sl.speed_of_sound_m_s - 340.29) < 0.1:
        print("[PASS] ISA 1976 sea-level density (1.225 kg/m^3) & speed of sound (340.29 m/s)")
    else:
        print(f"[FAIL] ISA sea-level mismatch: {sl}")
        failures += 1

    # Test 2: Transonic wave-drag peak
    if drag_coefficient(1.15) > drag_coefficient(0.6) and drag_coefficient(1.15) > drag_coefficient(3.0):
        print("[PASS] Transonic drag spike verified (Cd peaks near Mach 1.15)")
    else:
        print("[FAIL] Transonic drag curve ordering invalid")
        failures += 1

    # Test 3: Inverse-square gravity decay at 400 km LEO
    g_sl = float(np.linalg.norm(inverse_square_gravity(np.array([EARTH_RADIUS_M, 0.0, 0.0]))))
    g_leo = float(np.linalg.norm(inverse_square_gravity(np.array([EARTH_RADIUS_M + 400000.0, 0.0, 0.0]))))
    if abs(g_sl - G0) < 0.03 and 8.65 < g_leo < 8.72:
        print(f"[PASS] Inverse-square gravity (SL={g_sl:.3f} m/s^2, 400km={g_leo:.3f} m/s^2)")
    else:
        print(f"[FAIL] Gravity check out of bounds: SL={g_sl}, LEO={g_leo}")
        failures += 1

    # Test 4: RK4 orbital energy conservation over 1 full circular 400 km orbit
    r0 = EARTH_RADIUS_M + 400000.0
    v0 = math.sqrt(EARTH_MU / r0)
    period = 2.0 * math.pi * math.sqrt((r0 ** 3) / EARTH_MU)
    state = np.array([r0, 0.0, 0.0, 0.0, v0, 0.0], dtype=float)

    def orbit_deriv(_, s):
        a = inverse_square_gravity(s[:3])
        return np.array([s[3], s[4], s[5], a[0], a[1], a[2]], dtype=float)

    e0 = 0.5 * (v0 ** 2) - EARTH_MU / r0
    steps = int(round(period))
    for _ in range(steps):
        state = rk4_step(orbit_deriv, 0.0, state, 1.0)

    r_end = float(np.linalg.norm(state[:3]))
    v_end = float(np.linalg.norm(state[3:6]))
    e_end = 0.5 * (v_end ** 2) - EARTH_MU / r_end
    rel_err = abs((e_end - e0) / e0)

    if rel_err < 1e-6:
        print(f"[PASS] RK4 1-orbit energy conservation (rel_err={rel_err:.2e})")
    else:
        print(f"[FAIL] RK4 energy drift too high: {rel_err:.2e}")
        failures += 1

    print(f"\nPhysics Verification: {4 - failures}/4 checks passed.")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
