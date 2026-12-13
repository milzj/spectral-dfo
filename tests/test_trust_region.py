"""Checks for the deterministic spectral trust-region solver."""

import numpy as np
import pytest

from spectral_dfo.objective import CachedObjective
from spectral_dfo.trust_region import run_trust_region


def test_cached_probe_and_trial_cost_no_extra_evaluations():
    calls = []

    def linear(x):
        calls.append(x[0])
        return x[0]

    objective = CachedObjective(linear)
    # Both orientations of the first probe and the full Cauchy step are known.
    for point in (-0.25, 0.25, -1.0):
        objective([point])
    result = run_trust_region(objective, [0.0], max_evals=5)

    assert result.n_hits == 2
    assert result.n_evals == len(calls) == len(set(calls)) == 5
    np.testing.assert_allclose(result.x, [-1.0])
    assert result.fun == -1.0


def test_regression_scales_both_rows_and_responses():
    objective = CachedObjective(lambda x: x[0] ** 2 + x[1])
    objective([0.25, 0.0])
    objective([0.50, 0.0])
    result = run_trust_region(objective, [0.0, 0.0], max_evals=5)

    # At delta = 1/4, the two reused rows have weights 1 and 2/5.
    # The spectral probe completes the orthogonal direction with slope 1.
    slope = (0.25 + (2 / 5) ** 2 * 2) / (1 + (2 / 5) ** 2 * 4)
    gradient = np.array([slope, 1.0])
    np.testing.assert_allclose(result.x, -gradient / np.linalg.norm(gradient))


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_incomplete_first_step_preserves_the_center(budget):
    objective = CachedObjective(lambda x: x.sum())
    result = run_trust_region(objective, [0.0, 0.0], max_evals=budget)

    assert result.status == "budget"
    assert result.n_evals == budget
    np.testing.assert_array_equal(result.x, [0.0, 0.0])


def test_good_boundary_step_doubles_the_radius():
    result = run_trust_region(lambda x: x[0], [0.0], max_evals=5)
    # Starting at zero, take steps of lengths one and two.
    np.testing.assert_allclose(result.x, [-3.0])
    assert result.fun == -3.0


def test_better_probe_replaces_unsuccessful_trial():
    result = run_trust_region(lambda x: (x[0] - 0.25) ** 2, [0.0], max_evals=3)
    np.testing.assert_allclose(result.x, [0.25])
    assert result.fun == 0.0


def test_repeated_rejections_shrink_the_radius_and_stop():
    objective = CachedObjective(lambda x: x[0] ** 2)
    result = run_trust_region(objective, [0.0], max_evals=100)

    assert result.status == "stalled"
    assert result.n_evals <= 1 + 12 * 2
    assert abs(objective.points[3, 0]) == pytest.approx(0.125)
    np.testing.assert_allclose(result.x, [0.0])


def test_flat_objective_stops_after_initial_model():
    result = run_trust_region(lambda x: 2.0, [0.0, 0.0], max_evals=100)
    assert result.status == "stationary"
    assert result.n_evals == 3


def test_nonfinite_sample_cannot_enter_the_model():
    result = run_trust_region(lambda x: 1.0 if x[0] == 0 else np.inf, [0.0], max_evals=10)
    assert result.status == "invalid_model"
    assert result.fun == 1.0


def test_cached_probe_retains_its_row_in_the_current_fit():
    objective = CachedObjective(lambda x: x[0] ** 2 + x[1])
    for point in ((0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25), (0.0, 0.50)):
        objective(point)
    result = run_trust_region(objective, [0.0, 0.0], max_evals=7)

    # The extra y sample makes x the weaker direction. Both signs of the x
    # probe are cached. Its extra row gives |g_x| = (1/4)/3 and g_y = 1.
    assert result.n_hits == 1
    assert result.n_evals == 7
    assert result.x[1] < 0
    assert abs(result.x[0] / result.x[1]) == pytest.approx(1 / 12)
