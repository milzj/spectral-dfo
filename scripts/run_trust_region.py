"""Generate the separate spectral trust-region and BOBYQA data profiles."""

import argparse
from pathlib import Path

import numpy as np

from scripts.plot_trust_region import plot_profiles
from scripts.run_benchmark import BUDGET, TOLERANCES, WIDTHS
from spectral_dfo import (
    CachedObjective,
    load_problems,
    run_modified_trust_region,
    run_pdfo,
    run_trust_region,
)
from spectral_dfo.perturbations import MODELS, observe
from spectral_dfo.profiles import data_profile, first_hits


def run_bobyqa(objective: CachedObjective, x0, *, max_evals: int) -> None:
    """Count distinct points even when PDFO counts a repeated request."""
    limit = max_evals
    while limit <= 4 * max_evals:
        result = run_pdfo(objective, x0.copy(), max_evals=limit)
        # PDFO status 3 means it reached the request limit.
        if objective.n_evals == max_evals or result.status != 3:
            return
        # PDFO has no resume operation. Replay the deterministic prefix from
        # the same cache and allow one more request per unused evaluation.
        limit += max_evals - objective.n_evals
    raise RuntimeError("BOBYQA repeatedly exhausted its request limit on cached values")


def run_pair(problem, model, epsilon, *, modified=False):
    """Record true values for scoring. Both solvers see only perturbed values."""
    budget = BUDGET * (problem.n + 1)

    def history(solver, **options):
        values = []

        def objective(y):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                value = float(problem.f(y))
                values.append(value)
                return observe(y, value, model, epsilon)

        cached = CachedObjective(objective, max_evals=budget)
        solver(cached, problem.x0.copy(), max_evals=budget, **options)
        return np.asarray(values)

    bobyqa = history(run_bobyqa)
    if modified:
        tr = history(run_modified_trust_region, epsilon=epsilon)
    else:
        tr = history(run_trust_region)
    return {"bobyqa": bobyqa, "tr": tr}


def compute_profiles(problems, *, modified=False):
    """Solve once per perturbation and error width, then score both tolerances."""
    problems = list(problems)
    profiles = {}
    for epsilon in WIDTHS:
        hits = {tau: {"tr": [], "bobyqa": []} for tau in TOLERANCES}
        for problem in problems:
            for model in MODELS:
                pair = run_pair(problem, model, epsilon, modified=modified)
                for tau in TOLERANCES:
                    for method, time in first_hits(pair, tau).items():
                        normalized = np.inf if time is None else time / (problem.n + 1)
                        hits[tau][method].append(normalized)
        for tau in TOLERANCES:
            profiles[epsilon, tau] = data_profile(hits[tau], BUDGET)
    return profiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--response",
        action="store_true",
        help="Generate Figure R1 comparing the spectral trust-region method with BOBYQA.",
    )
    # Keep the previous command and its output path working.
    options.add_argument("--modified", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "output" / "trust-region"
    if args.response:
        output = output / "response"
    filename = "modified-spectral-tr-bobyqa.pdf" if args.modified else "spectral-tr-bobyqa.pdf"
    use_response_solver = args.response or args.modified
    profiles = compute_profiles(load_problems(), modified=use_response_solver)
    plot_profiles(profiles, output / filename, modified=use_response_solver)
