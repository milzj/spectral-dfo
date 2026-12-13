"""Small examples for DFD's budget, line search and sampling rules."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectral_dfo import dfd
from spectral_dfo.dfd import _gradient, _prior, run_dfd
from spectral_dfo.objective import CachedObjective


@pytest.mark.parametrize("estimator", ["forward", "coordinate", "spectral"])
def test_trial_that_matches_a_probe_is_free(estimator):
    # In one dimension, g(x) = -x gives a first probe and a trial both at 1.
    calls = []

    def decreasing(x):
        calls.append(x[0])
        return -x[0]

    objective = CachedObjective(decreasing)
    result = run_dfd(objective, [0.0], xi_f=0.25, max_evals=3, estimator=estimator)

    np.testing.assert_allclose(calls, [0.0, 1.0, 2.0])
    assert result.n_evals == 3
    assert result.n_hits >= 1
    assert result.status == "budget"


@pytest.mark.parametrize("estimator", ["forward", "coordinate", "spectral"])
def test_flat_observations_cannot_cause_an_infinite_loop(estimator):
    result = run_dfd(lambda x: 4.0, [0.0], xi_f=0.25, max_evals=100, estimator=estimator)

    assert result.status == "cycle"
    assert result.n_evals == 2
    assert result.n_hits > 0
    np.testing.assert_array_equal(result.x, [0.0])
    assert result.fun == 4.0


@pytest.mark.parametrize("budget", [1, 2, 3, 4])
def test_budget_may_end_during_sampling_or_on_the_trial(budget):
    # Two probes give gradient (1, 1). The first trial costs the fourth call.
    result = run_dfd(np.sum, [0.0, 0.0], xi_f=0.5, max_evals=budget)

    assert result.n_evals == budget
    assert result.status == "budget"
    expected = [-0.5, -0.5] if budget == 4 else [0.0, 0.0]
    np.testing.assert_array_equal(result.x, expected)


def test_last_probe_finishes_the_run_before_another_trial():
    # A zero gradient would otherwise prompt a cached trial at the initial point.
    result = run_dfd(lambda x: 1.0, [0.0], xi_f=0.25, max_evals=2)

    assert result.status == "budget"
    assert result.n_evals == 2
    assert result.n_hits == 0


def test_bidirectional_search_starts_at_dimension_and_stops_at_index_thirty():
    # Every nonzero point is worse than the starting point.
    objective = CachedObjective(lambda x: float(np.any(x)))
    result = run_dfd(objective, np.zeros(4), xi_f=1.0, max_evals=500, estimator="forward")

    # Each test uses four probes and a trial. The first probe has length sqrt(4/L).
    lengths = objective.points[1::5, 0]
    np.testing.assert_allclose(4.0 / lengths[:5] ** 2, [4.0, 2.0, 8.0, 1.0, 16.0])
    assert len(lengths) == 61
    assert result.status == "line_search"


def test_accepted_lipschitz_estimate_is_used_on_the_next_iteration():
    # Reject the trial at -1. Accept -2 with L = 1/2, so the next radius is sqrt(2).
    objective = CachedObjective(lambda x: 0.0 if x[0] == -1 else x[0])
    run_dfd(objective, [0.0], xi_f=0.25, max_evals=6, estimator="forward")

    np.testing.assert_allclose(
        objective.points[:, 0], [0.0, 1.0, -1.0, np.sqrt(2), -2.0, -2.0 + np.sqrt(2)]
    )


def test_decrease_of_one_tenth_fails_the_one_ninth_rule():
    # A gradient of 1 at L = 1 requires a decrease of at least 1/9.
    values = {0.0: 0.0, 1.0: 1.0, -1.0: -0.1}
    result = run_dfd(lambda x: values[x[0]], [0.0], xi_f=0.25, max_evals=3)

    assert result.fun == 0.0
    np.testing.assert_array_equal(result.x, [0.0])


def test_one_saved_neighbor_contributes_to_the_first_regression():
    objective = CachedObjective(lambda x: 2 * x[0] - 3 * x[1])
    objective([0.0, 0.5])
    center = np.zeros(2)
    value = objective(center)

    # The saved point gives the second slope. Only the first axis needs a probe.
    gradient = _gradient(objective, center, value, 1.0, "coordinate")

    np.testing.assert_allclose(gradient, [2.0, -3.0])
    np.testing.assert_array_equal(objective.points, [[0, 0.5], [0, 0], [1, 0]])


def test_reuse_excludes_the_center_before_selecting_25_nearest_sites():
    objective = CachedObjective(np.sum)
    for coordinate in [0, 25, -25, *range(1, 25)]:
        objective(np.array([float(coordinate)]))

    # Both signs of 25 are equally close. The earlier observation wins the tie.
    _, values = _prior(objective, np.zeros(1), delta=13.0)
    np.testing.assert_array_equal(values, np.arange(1, 26))


def test_reuse_includes_the_boundary_and_skips_invalid_values():
    objective = CachedObjective(lambda x: np.inf if x[0] == 1 else x[0])
    for coordinate in range(4):
        objective(np.array([float(coordinate)]))

    _, values = _prior(objective, np.zeros(1), delta=1.0)
    np.testing.assert_array_equal(values, [2.0])


def test_two_identical_design_directions_use_one_call_and_two_rows(monkeypatch):
    # The last three axes already have ample information. Both new directions
    # can point along the first axis without changing the optimal spectrum.
    objective = CachedObjective(lambda x: x[0] ** 2)
    objective(np.zeros(4))
    for point in np.diag([0.5, 2.0, 2.0, 2.0]):
        objective(point)

    def repeated_design(*, X0, k, fewest_distinct_points):
        assert k == 2
        assert fewest_distinct_points is False
        return SimpleNamespace(X=np.array([[1, 1], [0, 0], [0, 0], [0, 0]]))

    monkeypatch.setattr(dfd, "compute_spectral_design_auto", repeated_design)
    gradient = _gradient(objective, np.zeros(4), 0.0, 1.0, "spectral")

    # The first coordinate fits rows 1/2, 1, 1 with responses 1/4, 1, 1.
    # Keeping just one of the new rows would instead give 9/10.
    np.testing.assert_allclose(gradient, [17 / 18, 0.0, 0.0, 0.0], atol=1e-14)
    assert objective.n_evals == 6
    assert objective.n_hits == 1


def test_repeated_coordinate_probe_supplies_a_row_without_another_call():
    # The prior lies on the first axis. The prescribed probe is also (1, 0).
    objective = CachedObjective(lambda x: x[0] ** 2)
    for coordinate in [0.0, 0.5, 1.0]:
        objective(np.array([coordinate, 0.0]))

    gradient = _gradient(objective, np.zeros(2), 0.0, 1.0, "coordinate")

    # Solve a rank-one fit with rows 1/2, 1, 1. The minimum-norm second entry is 0.
    np.testing.assert_allclose(gradient, [17 / 18, 0.0])
    assert objective.n_evals == 3
    assert objective.n_hits == 1


def test_spectral_design_completes_the_missing_direction():
    objective = CachedObjective(lambda x: 2 * x[0] - 3 * x[1])
    for coordinate in [0.0, 0.5, 1.0]:
        objective(np.array([coordinate, 0.0]))

    gradient = _gradient(objective, np.zeros(2), 0.0, 1.0, "spectral")

    np.testing.assert_allclose(gradient, [2.0, -3.0])
    assert objective.n_evals == 4


@pytest.mark.parametrize("xi_f", [0, -1, np.inf, np.nan])
def test_dfd_requires_a_positive_finite_error_bound(xi_f):
    with pytest.raises(ValueError, match="xi_f"):
        run_dfd(np.sum, [1.0], xi_f=xi_f, max_evals=10)
