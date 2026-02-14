import numpy as np
import pytest

from enzyme_kinetics.utils import simulate, plot_timecourse


def _matplotlib_available():
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        return True
    except Exception:
        return False


def _simple_ode(t, y, k):
    """dy/dt = -k*y  (exponential decay)."""
    return [-k * y[0]]


def test_simulate_returns_expected_shape():
    t, y = simulate(_simple_ode, y0=[10.0], t_span=(0, 5), args=(1.0,))
    assert t.shape == (500,)
    assert y.shape == (1, 500)


def test_simulate_custom_t_points():
    t, y = simulate(_simple_ode, y0=[10.0], t_span=(0, 5), args=(1.0,),
                    t_points=100)
    assert t.shape == (100,)
    assert y.shape == (1, 100)


def test_simulate_exponential_decay():
    k = 0.5
    y0 = [10.0]
    t, y = simulate(_simple_ode, y0=y0, t_span=(0, 10), args=(k,))
    expected = y0[0] * np.exp(-k * t)
    np.testing.assert_allclose(y[0], expected, rtol=1e-2)


@pytest.mark.skipif(
    not _matplotlib_available(), reason="matplotlib not usable in this environment"
)
def test_plot_timecourse_returns_axes(tmp_path):
    import matplotlib
    matplotlib.use("Agg")

    t = np.linspace(0, 1, 50)
    y = np.stack([np.sin(t), np.cos(t)])
    ax = plot_timecourse(t, y, species_names=["sin", "cos"], title="test")
    assert ax is not None
