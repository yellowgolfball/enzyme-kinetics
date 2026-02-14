import numpy as np
import pytest

from enzyme_kinetics.michaelis_menten import (
    mm_full_ode, mm_qssa_ode, mm_qssa_rate,
)
from enzyme_kinetics.utils import simulate


class TestMMFullODE:
    """Tests for the full 4-species Michaelis-Menten ODE."""

    def test_conservation_of_enzyme(self):
        """E + ES should remain constant (= E_total) throughout."""
        E0, S0 = 1.0, 10.0
        k1, k_1, k2 = 0.1, 0.05, 0.02
        t, y = simulate(mm_full_ode, y0=[E0, S0, 0.0, 0.0],
                        t_span=(0, 200), args=(k1, k_1, k2))
        E_total = y[0] + y[2]  # E + ES
        np.testing.assert_allclose(E_total, E0, atol=1e-6)

    def test_substrate_fully_consumed(self):
        """At long times, virtually all substrate should be converted to product."""
        E0, S0 = 1.0, 10.0
        k1, k_1, k2 = 0.1, 0.05, 0.02
        t, y = simulate(mm_full_ode, y0=[E0, S0, 0.0, 0.0],
                        t_span=(0, 2000), args=(k1, k_1, k2))
        P_final = y[3, -1]
        assert P_final > 0.95 * S0

    def test_mass_conservation(self):
        """S + ES + P should equal S0 at all times."""
        E0, S0 = 1.0, 10.0
        k1, k_1, k2 = 0.1, 0.05, 0.02
        t, y = simulate(mm_full_ode, y0=[E0, S0, 0.0, 0.0],
                        t_span=(0, 200), args=(k1, k_1, k2))
        total = y[1] + y[2] + y[3]  # S + ES + P
        np.testing.assert_allclose(total, S0, atol=1e-5)


class TestMMQSSA:
    """Tests for the quasi-steady-state approximation."""

    def test_product_equals_substrate_consumed(self):
        """S + P = S0 at all times."""
        Vmax, Km = 0.02, 0.5
        S0 = 10.0
        t, y = simulate(mm_qssa_ode, y0=[S0, 0.0],
                        t_span=(0, 500), args=(Vmax, Km))
        total = y[0] + y[1]
        np.testing.assert_allclose(total, S0, atol=1e-6)

    def test_qssa_matches_full_when_E_small(self):
        """QSSA should match the full ODE when E_total << S_0."""
        k1, k_1, k2 = 1.0, 0.5, 0.1
        E0 = 0.01  # much less than S0
        S0 = 10.0
        Km = (k_1 + k2) / k1
        Vmax = k2 * E0

        t_full, y_full = simulate(mm_full_ode, y0=[E0, S0, 0.0, 0.0],
                                  t_span=(0, 5000), args=(k1, k_1, k2))
        t_qssa, y_qssa = simulate(mm_qssa_ode, y0=[S0, 0.0],
                                  t_span=(0, 5000), args=(Vmax, Km))

        # Compare product at final time
        P_full = y_full[3, -1]
        P_qssa = y_qssa[1, -1]
        np.testing.assert_allclose(P_full, P_qssa, rtol=0.05)


class TestMMRate:
    def test_rate_at_Km(self):
        """v(S=Km) should equal Vmax/2."""
        Vmax, Km = 2.0, 5.0
        v = mm_qssa_rate(Km, Vmax, Km)
        np.testing.assert_allclose(v, Vmax / 2)

    def test_rate_at_high_S(self):
        """At very high [S], rate should approach Vmax."""
        Vmax, Km = 2.0, 5.0
        v = mm_qssa_rate(1e6, Vmax, Km)
        np.testing.assert_allclose(v, Vmax, rtol=1e-4)

    def test_rate_vectorized(self):
        S = np.array([0.0, 1.0, 5.0, 100.0])
        v = mm_qssa_rate(S, 1.0, 5.0)
        assert v.shape == (4,)
        assert v[0] == 0.0
