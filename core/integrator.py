import numpy as np


def rk4_step(deriv_fn, t: float, state: np.ndarray, dt: float) -> np.ndarray:
    """Advance state vector by dt using 4th-order Runge-Kutta integration."""
    k1 = deriv_fn(t, state)
    k2 = deriv_fn(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = deriv_fn(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = deriv_fn(t + dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
