"""Shared utilities for ODE solving, plotting, and interactive widgets."""

import numpy as np
from scipy.integrate import solve_ivp


def simulate(ode_func, y0, t_span, args=(), t_points=500, method="RK45"):
    """Integrate an ODE system using scipy.integrate.solve_ivp.

    Parameters
    ----------
    ode_func : callable
        Right-hand side of the ODE system, ``f(t, y, *args)``.
    y0 : array_like
        Initial state vector.
    t_span : tuple of float
        ``(t_start, t_end)``.
    args : tuple, optional
        Extra arguments passed to *ode_func*.
    t_points : int, optional
        Number of evenly spaced evaluation points (default 500).
    method : str, optional
        Integration method (default ``'RK45'``).

    Returns
    -------
    t : ndarray, shape (t_points,)
        Time points.
    y : ndarray, shape (n_species, t_points)
        Solution array.
    """
    t_eval = np.linspace(t_span[0], t_span[1], t_points)
    sol = solve_ivp(
        ode_func, t_span, y0, method=method, t_eval=t_eval, args=args,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    return sol.t, sol.y


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_timecourse(t, y, species_names=None, title="", ax=None):
    """Plot concentration vs. time for each species.

    Parameters
    ----------
    t : array_like
        Time points.
    y : array_like, shape (n_species, n_points)
        Concentration data.
    species_names : list of str, optional
        Labels for each species.
    title : str, optional
        Plot title.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Created if *None*.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    n_species = y.shape[0]
    if species_names is None:
        species_names = [f"y{i}" for i in range(n_species)]

    for i, name in enumerate(species_names):
        ax.plot(t, y[i], label=name, linewidth=2)

    ax.set_xlabel("Time")
    ax.set_ylabel("Concentration")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_rate_curve(rate_func, S_range, params, ax=None,
                    xlabel="[S]", ylabel="v", label=None):
    """Plot steady-state rate vs. substrate concentration.

    Parameters
    ----------
    rate_func : callable
        ``rate_func(S, *params)`` returning reaction rate.
    S_range : tuple of float
        ``(S_min, S_max)`` for the x-axis.
    params : tuple
        Extra arguments forwarded to *rate_func*.
    ax : matplotlib.axes.Axes, optional
    xlabel, ylabel : str, optional
    label : str, optional
        Curve label for the legend.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    S = np.linspace(S_range[0], S_range[1], 500)
    v = rate_func(S, *params)

    ax.plot(S, v, linewidth=2, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if label is not None:
        ax.legend()
    return ax


def plot_rate_surface(rate_func, A_range, B_range, params, ax=None,
                      xlabel="[A]", ylabel="[B]", zlabel="v"):
    """Plot a 3-D surface of reaction rate over two substrate concentrations.

    Parameters
    ----------
    rate_func : callable
        ``rate_func(A, B, *params)``.
    A_range, B_range : tuple of float
        ``(min, max)`` for each axis.
    params : tuple
        Extra arguments forwarded to *rate_func*.
    ax : mpl_toolkits.mplot3d.Axes3D, optional

    Returns
    -------
    ax
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")

    A = np.linspace(A_range[0], A_range[1], 80)
    B = np.linspace(B_range[0], B_range[1], 80)
    A_grid, B_grid = np.meshgrid(A, B)
    V = rate_func(A_grid, B_grid, *params)

    ax.plot_surface(A_grid, B_grid, V, cmap="viridis", alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_zlabel(zlabel)
    return ax


# ---------------------------------------------------------------------------
# ipywidgets helpers
# ---------------------------------------------------------------------------

def create_slider(name, min_val, max_val, step, default):
    """Create a styled FloatSlider for use in interactive notebooks.

    Parameters
    ----------
    name : str
        Description shown next to the slider.
    min_val, max_val, step, default : float
        Slider range and initial value.

    Returns
    -------
    ipywidgets.FloatSlider
    """
    import ipywidgets as widgets

    return widgets.FloatSlider(
        value=default, min=min_val, max=max_val, step=step,
        description=name, continuous_update=False,
        style={"description_width": "initial"},
        layout=widgets.Layout(width="450px"),
    )


def interactive_timecourse(ode_func, y0_defaults, param_ranges, species_names,
                           t_span=(0, 100)):
    """Build an ipywidgets interactive for any ODE model.

    Parameters
    ----------
    ode_func : callable
        ODE right-hand side ``f(t, y, *args)``.
    y0_defaults : dict
        ``{species_name: default_value}`` for initial conditions.
    param_ranges : dict
        ``{param_name: (min, max, step, default)}`` for each parameter.
    species_names : list of str
        Names matching the ODE state vector order.
    t_span : tuple of float, optional

    Returns
    -------
    ipywidgets.interactive
    """
    import ipywidgets as widgets
    import matplotlib.pyplot as plt

    sliders = {}
    for name, (lo, hi, step, default) in {**{
        f"{s}_0": (0.01, 100.0, 0.1, v)
        for s, v in y0_defaults.items()
    }, **param_ranges}.items():
        sliders[name] = create_slider(name, lo, hi, step, default)

    ic_names = [f"{s}_0" for s in y0_defaults]

    def _update(**kwargs):
        y0 = [kwargs[n] for n in ic_names]
        args = tuple(kwargs[p] for p in param_ranges)
        t, y = simulate(ode_func, y0, t_span, args=args)
        fig, ax = plt.subplots(figsize=(9, 5))
        plot_timecourse(t, y, species_names=species_names, ax=ax)
        plt.tight_layout()
        plt.show()

    return widgets.interactive(_update, **sliders)
