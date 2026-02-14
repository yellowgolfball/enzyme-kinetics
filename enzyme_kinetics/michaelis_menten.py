"""Michaelis-Menten enzymatic kinetics.

Reaction scheme::

    E + S  <==>  ES  -->  E + P
           k1/k_1     k2

Full ODE (4 species) and quasi-steady-state approximation (QSSA, 2 species).
"""


def mm_full_ode(t, y, k1, k_1, k2):
    """Full Michaelis-Menten ODE system.

    State vector: ``y = [E, S, ES, P]``

    Parameters: k1 (association), k_1 (dissociation), k2 (catalytic).
    """
    E, S, ES, P = y
    E = max(E, 0.0)
    S = max(S, 0.0)
    ES = max(ES, 0.0)

    dE = -k1 * E * S + (k_1 + k2) * ES
    dS = -k1 * E * S + k_1 * ES
    dES = k1 * E * S - (k_1 + k2) * ES
    dP = k2 * ES
    return [dE, dS, dES, dP]


def mm_qssa_ode(t, y, Vmax, Km):
    """Michaelis-Menten QSSA ODE.

    State vector: ``y = [S, P]``

    Valid when ``[E_total] << [S_0]``.
    """
    S, P = y
    S = max(S, 0.0)
    v = Vmax * S / (Km + S)
    return [-v, v]


def mm_qssa_rate(S, Vmax, Km):
    """Steady-state Michaelis-Menten rate: v = Vmax * S / (Km + S).

    Accepts scalar or array *S*.
    """
    import numpy as np
    S = np.asarray(S, dtype=float)
    return Vmax * S / (Km + S)


def mm_full_default_params():
    """Reasonable defaults for the full ODE: (k1, k_1, k2)."""
    return {"k1": 0.1, "k_1": 0.05, "k2": 0.02}


def mm_qssa_default_params():
    """Reasonable defaults for the QSSA ODE: (Vmax, Km)."""
    return {"Vmax": 0.02, "Km": 0.5}
