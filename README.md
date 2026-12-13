# spectral-dfo

[![DOI](https://zenodo.org/badge/1236889430.svg)](https://doi.org/10.5281/zenodo.20209975)
[![arXiv](https://img.shields.io/badge/arXiv-2605.27837-b31b1b.svg)](https://arxiv.org/abs/2605.27837)

This package accompanies [Optimal Spectral Design with Prior Information](https://arxiv.org/abs/2605.27837)
by Anton J. Kleywegt, Johannes Milz, Mohit Singh, and Weijun Xie.
The paper compares spectral designs, coordinate designs and forward differences
in the derivative-free method with dynamic step line search (DFD).

## Generate the six data profiles

From the repository root, set up the reference environment with Python 3.14.7.
The setup script fetches the [BenDFO sources](https://github.com/POptUS/BenDFO/tree/5f06c29e2deee4a0a1931bcd610b6af62136388d)
in `scripts/BenDFO`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
bash scripts/setup.sh
```

To regenerate the figures, you can delete `output/` and run the same command
used to produce the PDFs below. The script creates the directories it needs.

```bash
python scripts/run_benchmark.py
```

| Error width | τ = 0.1 | τ = 0.01 |
| --- | --- | --- |
| 0.1 | [PDF](output/epsilon-1e-1/data_profile_tau1e-1.pdf) | [PDF](output/epsilon-1e-1/data_profile_tau1e-2.pdf) |
| 0.01 | [PDF](output/epsilon-1e-2/data_profile_tau1e-1.pdf) | [PDF](output/epsilon-1e-2/data_profile_tau1e-2.pdf) |
| 0.001 | [PDF](output/epsilon-1e-3/data_profile_tau1e-1.pdf) | [PDF](output/epsilon-1e-3/data_profile_tau1e-2.pdf) |

Each width combines 53 smooth BenDFO starts with the [five deterministic errors](src/spectral_dfo/perturbations.py)
from Section 4.2. DFD uses half the width as its per-value error bound, starts
at $L_0=d$ and tries $L,L/2,2L,\ldots$ through index 30. The trial order follows
[Tran's implementation](https://github.com/dattran24/Derivative-free/blob/575b488fbfe1a321feb0b97ab48c5e68ca18a207/dfree.py#L18-L48).
The decrease coefficient is $1/9$.

Each method has a budget of $50(d+1)$ evaluations per case. Only the perturbed
values guide the solver. The lowest true value found by the three methods
defines the reference for that case. Each curve shows the fraction of all 265
cases reaching the target by the indicated normalized budget.

## Evaluations and regression

Both DFD and the first-order spectral trust-region method accept a deterministic
Python callable. Each solver creates a fresh evaluation table. Pass a
`CachedObjective` directly to inspect the points and values after the run.

```python
from spectral_dfo import CachedObjective, run_dfd

objective = CachedObjective(lambda y: y @ y)
result = run_dfd(objective, [1.0, 2.0], xi_f=0.001, max_evals=150)
print(result.x, result.fun, result.n_evals, result.n_hits)
```

A dictionary stores one entry per distinct point. Exact matches of the
floating-point coordinates reuse the observation at no evaluation cost. Two
different points with the same observed value still count separately. Use a
fresh table when changing the objective or perturbation.

Both spectral methods use Algorithm 1 of [spectraldesign v4](https://zenodo.org/records/25163356)
with `fewest_distinct_points=False`. With no prior, the initial design is the
coordinate basis. Each distinct reused site enters the prior once. If a design
vector occurs $m$ times among the columns of $X$, its squared residual enters
the least-squares sum $m$ times. This preserves the contribution $m x x^\top$
to $X X^\top$ even though only one function value is needed.

The two DFD regression variants use unweighted least squares with up to 25
nearby historical sites within twice the sampling radius, excluding the center.
BOBYQA is optional through the `bobyqa` extra. The paper script runs only DFD.

## Run the spectral trust-region method

The [first-order trust-region solver](src/spectral_dfo/trust_region.py) uses
spectral designs and weights the observations it reuses. To run it on your own
objective, install the package with `python -m pip install -e .` from the
repository root. This example requires neither BenDFO nor PDFO.

Pass a deterministic function that takes a one-dimensional NumPy array and
returns a scalar, a starting point `x0`, and an evaluation budget `max_evals`.

```python
from spectral_dfo import run_trust_region


def objective(y):
    return (y[0] - 1.0) ** 2 + 2.0 * (y[1] + 2.0) ** 2


result = run_trust_region(objective, x0=[0.0, 0.0], max_evals=100)
print(result.x, result.fun)
print(result.n_evals, result.n_hits, result.status)
```

The minimum is zero at `[1, -2]`. The solver returns the last accepted point
(`result.x`) and its objective value (`result.fun`). Only distinct evaluations
(`n_evals`) count toward the budget. Repeated requests (`n_hits`) use cached
values. The stopping reason (`status`) is `"budget"` if the solver uses all
100 evaluations.

## Tests

After setup, install the development tools with `python -m pip install -e ".[dev]"`.
Run `python -m pytest` for the solver tests and a small BenDFO benchmark.
