import math
from dataclasses import dataclass

R_AIR = 287.05287
GAMMA_AIR = 1.4
G0 = 9.80665
SEA_LEVEL_PRESSURE_PA = 101325.0

# US Standard Atmosphere 1976 layers: (h_base_m, T_base_K, lapse_K_per_m, P_base_Pa)
_ISA_LAYERS = [
    (0.0,     288.15, -0.0065, 101325.0),
    (11000.0, 216.65,  0.0,     22632.06),
    (20000.0, 216.65,  0.0010,   5474.889),
    (32000.0, 228.65,  0.0028,    868.0187),
    (47000.0, 270.65,  0.0,       110.9063),
    (51000.0, 270.65, -0.0028,     66.93887),
    (71000.0, 214.65, -0.0020,      3.956420),
]


@dataclass(frozen=True)
class AtmoState:
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_m_s: float


def sample_atmosphere(altitude_m: float) -> AtmoState:
    """Evaluate US Standard Atmosphere 1976 properties at geometric altitude (m)."""
    h = max(0.0, altitude_m)
    if h >= 150000.0:
        return AtmoState(186.95, 0.0, 0.0, 274.0)

    if h > 86000.0:
        # Smooth exponential transition above mesopause to vacuum
        t_top = 186.946
        p_86 = 0.37338
        scale_h = 6500.0
        p = p_86 * math.exp(-(h - 86000.0) / scale_h)
        rho = p / (R_AIR * t_top)
        a = math.sqrt(GAMMA_AIR * R_AIR * t_top)
        return AtmoState(t_top, p, rho, a)

    layer = _ISA_LAYERS[0]
    for candidate in _ISA_LAYERS:
        if h >= candidate[0]:
            layer = candidate
        else:
            break

    h_b, t_b, lapse, p_b = layer
    dh = h - h_b

    if abs(lapse) < 1e-12:
        temp = t_b
        press = p_b * math.exp(-G0 * dh / (R_AIR * t_b))
    else:
        temp = t_b + lapse * dh
        press = p_b * (temp / t_b) ** (-G0 / (R_AIR * lapse))

    rho = press / (R_AIR * temp)
    a = math.sqrt(GAMMA_AIR * R_AIR * temp)
    return AtmoState(temp, press, rho, a)
