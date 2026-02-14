"""Reversible enzyme inhibition models (QSSA).

All ODEs use state vector ``y = [S, P]`` with inhibitor concentration *I*
treated as a constant parameter (excess-inhibitor assumption).
"""

import numpy as np


# ---------------------------------------------------------------------------
# ODE systems
# ---------------------------------------------------------------------------

def competitive_inhibition_ode(t, y, Vmax, Km, Ki, I):
    """Competitive inhibition: inhibitor competes with substrate for free enzyme.

    Apparent Km increases; Vmax unchanged.
    """
    S, P = y
    S = max(S, 0.0)
    Km_app = Km * (1.0 + I / Ki)
    v = Vmax * S / (Km_app + S)
    return [-v, v]


def uncompetitive_inhibition_ode(t, y, Vmax, Km, Ki, I):
    """Uncompetitive inhibition: inhibitor binds only the ES complex.

    Both apparent Km and apparent Vmax decrease.
    """
    S, P = y
    S = max(S, 0.0)
    alpha_prime = 1.0 + I / Ki
    v = Vmax * S / (Km + alpha_prime * S)
    return [-v, v]


def noncompetitive_inhibition_ode(t, y, Vmax, Km, Ki, I):
    """Non-competitive inhibition: inhibitor binds E and ES with equal affinity.

    Vmax decreases; Km unchanged.
    """
    S, P = y
    S = max(S, 0.0)
    alpha = 1.0 + I / Ki
    v = (Vmax / alpha) * S / (Km + S)
    return [-v, v]


def mixed_inhibition_ode(t, y, Vmax, Km, Kic, Kiu, I):
    """Mixed inhibition: inhibitor binds E (Kic) and ES (Kiu) with different affinities.

    Reduces to competitive when Kiu -> inf, non-competitive when Kic == Kiu.
    """
    S, P = y
    S = max(S, 0.0)
    alpha = 1.0 + I / Kic
    alpha_prime = 1.0 + I / Kiu
    v = Vmax * S / (alpha * Km + alpha_prime * S)
    return [-v, v]


# ---------------------------------------------------------------------------
# Steady-state rate functions (scalar or array S)
# ---------------------------------------------------------------------------

def competitive_rate(S, Vmax, Km, Ki, I):
    S = np.asarray(S, dtype=float)
    Km_app = Km * (1.0 + I / Ki)
    return Vmax * S / (Km_app + S)


def uncompetitive_rate(S, Vmax, Km, Ki, I):
    S = np.asarray(S, dtype=float)
    alpha_prime = 1.0 + I / Ki
    return Vmax * S / (Km + alpha_prime * S)


def noncompetitive_rate(S, Vmax, Km, Ki, I):
    S = np.asarray(S, dtype=float)
    alpha = 1.0 + I / Ki
    return (Vmax / alpha) * S / (Km + S)


def mixed_rate(S, Vmax, Km, Kic, Kiu, I):
    S = np.asarray(S, dtype=float)
    alpha = 1.0 + I / Kic
    alpha_prime = 1.0 + I / Kiu
    return Vmax * S / (alpha * Km + alpha_prime * S)
