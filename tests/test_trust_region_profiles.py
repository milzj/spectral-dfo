"""Checks for the two-solver comparison, separate from the DFD figures."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_trust_region as comparison
from scripts.plot_trust_region import plot_profiles
from spectral_dfo import CachedObjective, load_problems


def test_a_repeated_bobyqa_request_does_not_consume_a_distinct_evaluation(monkeypatch):
    visited = []

    def evaluate(x):
        visited.append(x[0])
        return x[0] ** 2

    def repeat_start(objective, x0, *, max_evals):
        # Three requests see only two sites. One more request reaches the third.
        for x in [x0, x0, [1.0], [0.0]][:max_evals]:
            objective(x)
        return SimpleNamespace(status=3)

    monkeypatch.setattr(comparison, "run_pdfo", repeat_start)
    comparison.run_bobyqa(CachedObjective(evaluate, max_evals=3), np.array([2.0]), max_evals=3)
    assert visited == [2, 1, 0]


def test_profiles_score_both_tolerances_from_the_same_pair_of_runs(monkeypatch):
    runs = []

    def example_pair(problem, model, epsilon):
        runs.append((model, epsilon))
        return {"tr": np.array([100, 8, 2]), "bobyqa": np.array([100, 15, 0])}

    monkeypatch.setattr(comparison, "run_pair", example_pair)
    profiles = comparison.compute_profiles([SimpleNamespace(n=2)])
    assert len(runs) == len(set(runs)) == 15
    assert len(profiles) == 6
    # The joint best is zero, so the two targets are 10 and 1.
    grid, loose = profiles[0.1, 0.1]
    np.testing.assert_allclose(grid, [0, 2 / 3, 1, 50])
    np.testing.assert_array_equal(loose["tr"], [0, 1, 1, 1])
    np.testing.assert_array_equal(loose["bobyqa"], [0, 0, 1, 1])
    _, strict = profiles[0.1, 0.01]
    assert strict["tr"][-1] == 0
    assert strict["bobyqa"][-1] == 1


@pytest.mark.integration
def test_trust_region_comparison_writes_one_six_panel_pdf(tmp_path):
    pytest.importorskip("pdfo")
    rosenbrock = next(p for p in load_problems() if p.nprob == 4)
    profiles = comparison.compute_profiles([rosenbrock])
    pdf = tmp_path / "trust-region" / "spectral-tr-bobyqa.pdf"
    plot_profiles(profiles, pdf)
    assert len(profiles) == 6
    assert pdf.read_bytes().startswith(b"%PDF-")
