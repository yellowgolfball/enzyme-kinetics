import numpy as np
import pytest

from enzyme_kinetics.cooperativity import hill_ode, hill_rate
from enzyme_kinetics.michaelis_menten import mm_qssa_rate
from enzyme_kinetics.utils import simulate


class TestHillRate:
    def test_half_saturation(self):
        """v(K_half) should equal Vmax/2 for any n."""
        for n in [0.5, 1.0, 2.0, 4.0]:
            v = hill_rate(5.0, Vmax=1.0, K_half=5.0, n=n)
            np.testing.assert_allclose(v, 0.5, rtol=1e-10)

    def test_n1_equals_mm(self):
        """With n=1, Hill rate should equal Michaelis-Menten."""
        S = np.linspace(0.1, 50, 200)
        Vmax, K = 2.0, 5.0
        v_hill = hill_rate(S, Vmax, K, n=1.0)
        v_mm = mm_qssa_rate(S, Vmax, K)
        np.testing.assert_allclose(v_hill, v_mm, rtol=1e-10)

    def test_sigmoidal_shape(self):
        """For n>1, the curve should be sigmoidal (steeper around K_half)."""
        S = np.linspace(0, 20, 500)
        v = hill_rate(S, Vmax=1.0, K_half=10.0, n=4.0)
        # At low S (much below K_half), rate should be very small
        assert v[50] < 0.01
        # At high S (much above K_half), rate should be close to Vmax
        assert v[-1] > 0.9


class TestHillODE:
    def test_mass_conservation(self):
        """S + P = S0 at all times."""
        S0 = 20.0
        t, y = simulate(hill_ode, y0=[S0, 0.0],
                        t_span=(0, 100), args=(1.0, 5.0, 2.0))
        total = y[0] + y[1]
        np.testing.assert_allclose(total, S0, atol=1e-6)
