"""Multi-substrate reaction kinetics (QSSA).

All ODEs use state vector ``y = [A, B, P, Q]`` for the reaction A + B -> P + Q.

Three mechanisms:
* Ping-pong (double displacement)
* Ordered sequential bi-bi
* Random sequential bi-bi
"""

import numpy as np


# ---------------------------------------------------------------------------
# ODE systems
# ---------------------------------------------------------------------------

def ping_pong_ode(t, y, Vmax, Km_A, Km_B):
    """Ping-pong bi-bi mechanism.

    Rate = Vmax*A*B / (Km_B*A + Km_A*B + A*B)

    Hallmark: no constant term in denominator (parallel Lineweaver-Burk lines).
    """
    A, B, P, Q = y
    A = max(A, 0.0)
    B = max(B, 0.0)
    denom = Km_B * A + Km_A * B + A * B
    v = Vmax * A * B / denom if denom > 0 else 0.0
    return [-v, -v, v, v]


def ordered_bibi_ode(t, y, Vmax, Km_A, Km_B, Ki_A):
    """Ordered sequential bi-bi mechanism.

    Substrate A must bind first, then B. Both bound before product release.

    Rate = Vmax*A*B / (Ki_A*Km_B + Km_B*A + Km_A*B + A*B)
    """
    A, B, P, Q = y
    A = max(A, 0.0)
    B = max(B, 0.0)
    denom = Ki_A * Km_B + Km_B * A + Km_A * B + A * B
    v = Vmax * A * B / denom if denom > 0 else 0.0
    return [-v, -v, v, v]


def random_bibi_ode(t, y, Vmax, Km_A, Km_B, Ki_A, Ki_B):
    """Random sequential bi-bi mechanism.

    Either substrate can bind first.

    Rate = Vmax*A*B / (Ki_A*Km_B + Km_B*A + Km_A*B + A*B)

    Ki_B is used in diagnostic plots (Lineweaver-Burk analysis).
    """
    A, B, P, Q = y
    A = max(A, 0.0)
    B = max(B, 0.0)
    denom = Ki_A * Km_B + Km_B * A + Km_A * B + A * B
    v = Vmax * A * B / denom if denom > 0 else 0.0
    return [-v, -v, v, v]


# ---------------------------------------------------------------------------
# Steady-state rate functions
# ---------------------------------------------------------------------------

def ping_pong_rate(A, B, Vmax, Km_A, Km_B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    denom = Km_B * A + Km_A * B + A * B
    return np.where(denom > 0, Vmax * A * B / denom, 0.0)


def ordered_bibi_rate(A, B, Vmax, Km_A, Km_B, Ki_A):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    denom = Ki_A * Km_B + Km_B * A + Km_A * B + A * B
    return np.where(denom > 0, Vmax * A * B / denom, 0.0)


def random_bibi_rate(A, B, Vmax, Km_A, Km_B, Ki_A, Ki_B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    denom = Ki_A * Km_B + Km_B * A + Km_A * B + A * B
    return np.where(denom > 0, Vmax * A * B / denom, 0.0)
