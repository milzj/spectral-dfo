"""Generate the six deterministic DFD data profiles for Section 4.2."""

from pathlib import Path

import numpy as np

from spectral_dfo import load_problems, run_dfd
from spectral_dfo.perturbations import MODELS, observe
from spectral_dfo.plotting import plot_data_profile
from spectral_dfo.profiles import data_profile, first_hits

WIDTHS = (0.1, 0.01, 0.001)
TOLERANCES = (0.1, 0.01)
ESTIMATORS = ("spectral", "coordinate", "forward")
BUDGET = 50


def run_one(problem, model: str, epsilon: float, estimator: str) -> np.ndarray:
    """Return the true objective values in order of actual evaluations."""
    history = []

    def objective(y):
        # DFD's exact lookup calls this function only for a new point.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            value = problem.f(y)
            history.append(value)
            return observe(y, value, model, epsilon)

    run_dfd(
        objective,
        problem.x0,
        xi_f=epsilon / 2,
        max_evals=BUDGET * (problem.n + 1),
        estimator=estimator,
    )
    return np.asarray(history)


def _label(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-")


def run_benchmark(problems, output: Path) -> None:
    """Solve each case once per method and score both tolerances from those runs."""
    problems = list(problems)
    for epsilon in WIDTHS:
        hits = {tau: {method: [] for method in ESTIMATORS} for tau in TOLERANCES}
        for problem in problems:
            for model in MODELS:
                histories = {
                    method: run_one(problem, model, epsilon, method) for method in ESTIMATORS
                }
                for tau in TOLERANCES:
                    for method, time in first_hits(histories, tau).items():
                        normalized = np.inf if time is None else time / (problem.n + 1)
                        hits[tau][method].append(normalized)

        folder = output / f"epsilon-{_label(epsilon)}"
        for tau in TOLERANCES:
            grid, fractions = data_profile(hits[tau], BUDGET)
            plot_data_profile(grid, fractions, folder / f"data_profile_tau{_label(tau)}.pdf")


if __name__ == "__main__":
    run_benchmark(load_problems(), Path(__file__).resolve().parents[1] / "output")
