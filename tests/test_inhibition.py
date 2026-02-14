import numpy as np
import pytest

from enzyme_kinetics.inhibition import (
    competitive_inhibition_ode, uncompetitive_inhibition_ode,
    noncompetitive_inhibition_ode, mixed_inhibition_ode,
    competitive_rate, uncompetitive_rate, noncompetitive_rate, mixed_rate,
)
from enzyme_kinetics.michaelis_menten import mm_qssa_rate
from enzyme_kinetics.utils import simulate


Vmax, Km, Ki = 1.0, 5.0, 2.0


class TestInhibitionReducesToMM:
    """With I=0, all inhibition models should behave like standard MM."""

    @pytest.mark.parametrize("ode_func,args", [
        (competitive_inhibition_ode, (Vmax, Km, Ki, 0.0)),
        (uncompetitive_inhibition_ode, (Vmax, Km, Ki, 0.0)),
        (noncompetitive_inhibition_ode, (Vmax, Km, Ki, 0.0)),
        (mixed_inhibition_ode, (Vmax, Km, Ki, Ki, 0.0)),
    ])
    def test_no_inhibitor_matches_mm(self, ode_func, args):
        S0 = 10.0
        t_inh, y_inh = simulate(ode_func, y0=[S0, 0.0],
                                t_span=(0, 100), args=args)
        from enzyme_kinetics.michaelis_menten import mm_qssa_ode
        t_mm, y_mm = simulate(mm_qssa_ode, y0=[S0, 0.0],
                              t_span=(0, 100), args=(Vmax, Km))
        np.testing.assert_allclose(y_inh[1, -1], y_mm[1, -1], rtol=1e-4)


class TestCompetitive:
    def test_high_substrate_overcomes_inhibitor(self):
        """At very high [S], competitive inhibition is overcome."""
        S = 1e6
        v_inh = competitive_rate(S, Vmax, Km, Ki, I=10.0)
        np.testing.assert_allclose(v_inh, Vmax, rtol=1e-3)


class TestUncompetitive:
    def test_apparent_vmax_decreases(self):
        """Apparent Vmax should decrease with increasing [I]."""
        S_high = 1e6
        v_no_inh = uncompetitive_rate(S_high, Vmax, Km, Ki, I=0.0)
        v_with_inh = uncompetitive_rate(S_high, Vmax, Km, Ki, I=5.0)
        assert v_with_inh < v_no_inh


class TestNoncompetitive:
    def test_rate_reduction_factor(self):
        """Rate should be reduced by factor 1/(1 + I/Ki) at any [S]."""
        I = 4.0
        expected_factor = 1.0 / (1.0 + I / Ki)
        for S in [1.0, 5.0, 50.0]:
            v_base = mm_qssa_rate(S, Vmax, Km)
            v_inh = noncompetitive_rate(S, Vmax, Km, Ki, I)
            np.testing.assert_allclose(v_inh, v_base * expected_factor, rtol=1e-10)


class TestMixed:
    def test_reduces_to_noncompetitive(self):
        """When Kic == Kiu, mixed should equal non-competitive."""
        S = np.linspace(0.1, 50, 100)
        I = 3.0
        v_mixed = mixed_rate(S, Vmax, Km, Ki, Ki, I)
        v_nc = noncompetitive_rate(S, Vmax, Km, Ki, I)
        np.testing.assert_allclose(v_mixed, v_nc, rtol=1e-10)

    def test_reduces_to_competitive(self):
        """When Kiu -> very large, mixed should approach competitive."""
        S = np.linspace(0.1, 50, 100)
        I = 3.0
        Kiu_large = 1e12
        v_mixed = mixed_rate(S, Vmax, Km, Ki, Kiu_large, I)
        v_comp = competitive_rate(S, Vmax, Km, Ki, I)
        np.testing.assert_allclose(v_mixed, v_comp, rtol=1e-6)
