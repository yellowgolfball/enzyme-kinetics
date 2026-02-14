import numpy as np
import pytest

from enzyme_kinetics.multisubstrate import (
    ping_pong_ode, ordered_bibi_ode, random_bibi_ode,
    ping_pong_rate, ordered_bibi_rate, random_bibi_rate,
)
from enzyme_kinetics.utils import simulate


Vmax, Km_A, Km_B = 1.0, 2.0, 3.0
Ki_A, Ki_B = 1.5, 2.5


class TestPingPong:
    def test_mass_conservation(self):
        """A(t) + P(t) = A0 and B(t) + Q(t) = B0."""
        A0, B0 = 10.0, 8.0
        t, y = simulate(ping_pong_ode, y0=[A0, B0, 0.0, 0.0],
                        t_span=(0, 100), args=(Vmax, Km_A, Km_B))
        np.testing.assert_allclose(y[0] + y[2], A0, atol=1e-5)
        np.testing.assert_allclose(y[1] + y[3], B0, atol=1e-5)

    def test_saturating_B_gives_mm_in_A(self):
        """When B >> Km_B, rate ~ Vmax*A/(Km_A + A)."""
        A = np.linspace(0.1, 20, 100)
        B_sat = 1e6
        v = ping_pong_rate(A, B_sat, Vmax, Km_A, Km_B)
        v_expected = Vmax * A / (Km_A + A)
        np.testing.assert_allclose(v, v_expected, rtol=1e-3)


class TestOrderedBiBi:
    def test_mass_conservation(self):
        A0, B0 = 10.0, 8.0
        t, y = simulate(ordered_bibi_ode, y0=[A0, B0, 0.0, 0.0],
                        t_span=(0, 100), args=(Vmax, Km_A, Km_B, Ki_A))
        np.testing.assert_allclose(y[0] + y[2], A0, atol=1e-5)
        np.testing.assert_allclose(y[1] + y[3], B0, atol=1e-5)

    def test_rate_at_saturating_substrates(self):
        """At very high [A] and [B], rate should approach Vmax."""
        v = ordered_bibi_rate(1e6, 1e6, Vmax, Km_A, Km_B, Ki_A)
        np.testing.assert_allclose(v, Vmax, rtol=1e-3)


class TestRandomBiBi:
    def test_mass_conservation(self):
        A0, B0 = 10.0, 8.0
        t, y = simulate(random_bibi_ode, y0=[A0, B0, 0.0, 0.0],
                        t_span=(0, 100), args=(Vmax, Km_A, Km_B, Ki_A, Ki_B))
        np.testing.assert_allclose(y[0] + y[2], A0, atol=1e-5)
        np.testing.assert_allclose(y[1] + y[3], B0, atol=1e-5)

    def test_rate_at_saturating_substrates(self):
        v = random_bibi_rate(1e6, 1e6, Vmax, Km_A, Km_B, Ki_A, Ki_B)
        np.testing.assert_allclose(v, Vmax, rtol=1e-3)
