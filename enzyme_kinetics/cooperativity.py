"""Hill equation for cooperative enzyme kinetics.

Models allosteric enzymes where substrate binding at one site influences
binding at other sites.

* n > 1: positive cooperativity (sigmoidal)
* n = 1: standard Michaelis-Menten
* n < 1: negative cooperativity
"""

import numpy as np


def hill_ode(t, y, Vmax, K_half, n):
    """Hill-equation ODE.

    State vector: ``y = [S, P]``

    Parameters: Vmax, K_half (half-saturation concentration), n (Hill coefficient).
    """
    S, P = y
    S = max(S, 0.0)
    v = Vmax * S**n / (K_half**n + S**n)
    return [-v, v]


def hill_rate(S, Vmax, K_half, n):
    """Steady-state Hill rate: v = Vmax * S^n / (K_half^n + S^n).

    Accepts scalar or array *S*.
    """
    S = np.asarray(S, dtype=float)
    return Vmax * S**n / (K_half**n + S**n)


def hill_default_params():
    """Reasonable defaults: (Vmax, K_half, n)."""
    return {"Vmax": 1.0, "K_half": 5.0, "n": 2.0}
