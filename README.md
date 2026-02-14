# Enzyme Kinetics ODE Models

ODE-based simulation of enzymatic kinetics, with interactive Jupyter notebooks for exploring parameter space.

## Models

- **Michaelis-Menten**: Full 4-species ODE and quasi-steady-state approximation (QSSA)
- **Inhibition**: Competitive, uncompetitive, non-competitive, and mixed inhibition
- **Cooperativity**: Hill equation for allosteric enzymes
- **Multi-substrate**: Ping-pong (double displacement), ordered and random sequential bi-bi

## Installation

```bash
# Core library
pip install -e .

# With notebook support (interactive widgets)
pip install -e ".[notebooks]"

# With dev dependencies (testing)
pip install -e ".[dev]"
```

## Quick Start

```python
from enzyme_kinetics import mm_full_ode
from enzyme_kinetics.utils import simulate, plot_timecourse

# Simulate Michaelis-Menten: E + S <=> ES -> E + P
# y0 = [E, S, ES, P], args = (k1, k_1, k2)
t, y = simulate(mm_full_ode, y0=[1.0, 10.0, 0.0, 0.0],
                t_span=(0, 100), args=(0.1, 0.05, 0.02))

plot_timecourse(t, y, species_names=["E", "S", "ES", "P"],
                title="Michaelis-Menten Full ODE")
```

## Interactive Notebooks

Launch Jupyter and open any notebook in `notebooks/`:

```bash
jupyter notebook notebooks/
```

Each notebook has interactive sliders for adjusting kinetic parameters in real time.
