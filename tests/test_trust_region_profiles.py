"""Checks for the two-solver comparison, separate from the DFD figures."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_trust_region as comparison
from scripts.plot_trust_region import _modified_figure, plot_profiles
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


@pytest.mark.parametrize("modified", [False, True])
def test_profiles_score_both_tolerances_from_the_same_pair_of_runs(monkeypatch, modified):
    runs = []

    def example_pair(problem, model, epsilon, *, modified):
        runs.append((model, epsilon, modified))
        return {"tr": np.array([100, 8, 2]), "bobyqa": np.array([100, 15, 0])}

    monkeypatch.setattr(comparison, "run_pair", example_pair)
    profiles = comparison.compute_profiles([SimpleNamespace(n=2)], modified=modified)
    assert all(flag == modified for _, _, flag in runs)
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


def test_modified_pair_uses_only_the_modified_solver_and_bobyqa(monkeypatch):
    problem = SimpleNamespace(n=1, x0=np.array([2.0]), f=lambda x: x[0] ** 2)

    def modified_solver(objective, x0, *, epsilon, max_evals):
        assert epsilon == 0.1
        assert max_evals == 100
        objective(x0)
        # The repeated request is cached. The observation is rounded to 0.2.
        assert objective([0.45]) == pytest.approx(0.2)
        objective([0.45])

    def bobyqa(objective, x0, *, max_evals):
        objective(x0)
        objective([0.0])

    def original_solver(*args, **kwargs):
        pytest.fail("The original method must not contribute to the modified pair.")

    monkeypatch.setattr(comparison, "run_modified_trust_region", modified_solver)
    monkeypatch.setattr(comparison, "run_trust_region", original_solver)
    monkeypatch.setattr(comparison, "run_bobyqa", bobyqa)
    pair = comparison.run_pair(problem, "round", 0.1, modified=True)

    # Targets use the true values at distinct sites, including trial points.
    assert set(pair) == {"tr", "bobyqa"}
    np.testing.assert_allclose(pair["tr"], [4, 0.45**2])
    np.testing.assert_allclose(pair["bobyqa"], [4, 0])


def test_each_response_panel_has_its_own_axes_caption_and_two_solver_legend():
    profiles = {
        (width, tau): ([0, 50], {"tr": [0, 0.9], "bobyqa": [0, 0.8]})
        for width in (0.1, 0.01, 0.001)
        for tau in (0.1, 0.01)
    }
    figure = _modified_figure(profiles)

    assert len(figure.subfigs) == 6
    for panel in figure.subfigs:
        (ax,) = panel.axes
        assert ax.get_xlabel() == r"Function evaluations / $(d+1)$"
        assert ax.get_ylabel() == "Fraction of problems solved"
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ["Modified spectral trust-region method", "BOBYQA"]
    captions = {panel.texts[0].get_text() for panel in figure.subfigs}
    assert len(captions) == 6
    assert all(r"\varepsilon" in caption and r"\tau" in caption for caption in captions)


@pytest.mark.integration
@pytest.mark.parametrize("modified", [False, True])
def test_trust_region_comparison_writes_one_six_panel_pdf(tmp_path, modified):
    pytest.importorskip("pdfo")
    rosenbrock = next(p for p in load_problems() if p.nprob == 4)
    profiles = comparison.compute_profiles([rosenbrock], modified=modified)
    pdf = tmp_path / "trust-region" / "spectral-tr-bobyqa.pdf"
    plot_profiles(profiles, pdf, modified=modified)
    assert len(profiles) == 6
    assert pdf.read_bytes().startswith(b"%PDF-")
