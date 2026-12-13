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
python -m scripts.run_benchmark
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

DFD and both first-order spectral trust-region methods accept a deterministic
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

All spectral variants use Algorithm 1 of [spectraldesign v4](https://zenodo.org/records/25163356)
with `fewest_distinct_points=False`. With no prior, the initial design is the
coordinate basis. Each distinct reused site enters the prior once. If a design
vector occurs $m$ times among the columns of $X$, its squared residual enters
the least-squares sum $m$ times. This preserves the contribution $m x x^\top$
to $X X^\top$ even though only one function value is needed.

The two DFD regression variants use unweighted least squares with up to 25
nearby historical sites within twice the sampling radius, excluding the center.
BOBYQA is optional through the `bobyqa` extra. The paper script runs only DFD.

## Generate the trust-region and BOBYQA data profiles

For the comparison in the response letter, follow the setup above through
`bash scripts/setup.sh`. You can skip the DFD run. From the repository root,
install the optional Python interface to BOBYQA and run

```bash
python -m pip install "pdfo==2.2.0"
python -m scripts.run_trust_region --modified
```

This creates `output/trust-region/modified-spectral-tr-bobyqa.pdf`. The six
panels compare only the [modified spectral trust-region method](src/spectral_dfo/modified_trust_region.py)
and BOBYQA. Each panel has its own axes and legend, as in the paper.
The captions (a)–(f) give the error width (0.1, 0.01 or 0.001 by row)
and tolerance (0.1 or 0.01 by column). Building PDFO from source may require a
Fortran compiler.

To reproduce the earlier comparison of the [original method](src/spectral_dfo/trust_region.py)
with BOBYQA, run `python -m scripts.run_trust_region` without the flag.
It writes `output/trust-region/spectral-tr-bobyqa.pdf`. Neither command
changes the six DFD figures.

Each comparison uses the same 53 BenDFO starts and five perturbations at
each error width. The budget is $50(d+1)$ distinct evaluations per solver
and case. Each pair sets its own reference using the lowest true value
either solver evaluated. Profiles count the first evaluation reaching
the target, including model probes and trial points.

Both trust-region methods weight nearby observations in the regression.
The modified method checks the design before sampling and uses a coordinate
fit if the smallest eigenvalue of the design Gram matrix is below the
number of regression equations divided by $4d$. It tries a conjugate
direction when it gives sufficient predicted descent and a shorter step
when the boundary trial fails to improve the observed value. It contracts
the radius by a factor of 0.7 on a zero fitted slope or insufficient progress.

The modified solver takes the full error width as `epsilon`, a bound on errors
in differences. It scores each fitted center using its slope norm and an
estimate of the model error. Its recommendation is the best observation
within `score / curvature_scale` of the lowest-scoring center. This uses the
cache without further evaluations. The comparison uses `curvature_scale=1`.
The result also reports the last accepted center and the stopping reason.

## Tests

After setup, install the development tools with `python -m pip install -e ".[dev]"`.
Run `python -m pytest` for the solver tests and a small BenDFO benchmark.
