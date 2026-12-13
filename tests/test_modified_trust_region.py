"""Behavior of the modified spectral trust-region method and its recommendation."""

import numpy as np
import pytest

from spectral_dfo import CachedObjective, run_modified_trust_region
from spectral_dfo.modified_trust_region import _boundary_step


def test_conjugate_step_is_orthogonal_to_the_gradient_change():
    previous = np.array([-1.0, 0.0])
    gradient = np.array([0.0, 1.0])
    last_step = np.array([1.0, 0.0])

    step = _boundary_step(gradient, np.sqrt(2), last_step, previous)

    np.testing.assert_allclose(step, [1.0, -1.0])
    assert step @ (gradient - previous) == pytest.approx(0.0)


def test_poor_descent_angle_restores_steepest_descent():
    # The conjugate correction would leave only the small second component.
    gradient = np.array([1.0, 0.01])
    previous = np.array([0.0, 0.01])
    step = _boundary_step(gradient, 1.0, np.array([1.0, 0.0]), previous)
    np.testing.assert_allclose(step, -gradient / np.linalg.norm(gradient))


def test_failed_boundary_trial_gets_one_shorter_quadratic_trial():
    objective = CachedObjective(lambda x: (x[0] - 0.4) ** 2)
    result = run_modified_trust_region(objective, [0.0], epsilon=0, max_evals=4)

    # The fitted slope is -0.55 and the full step raises the value by 0.2.
    # The interpolating quadratic has its minimum at 0.55 / (2 * 0.75).
    np.testing.assert_allclose(objective.points[:, 0], [0, 0.25, 1, 11 / 30])
    np.testing.assert_allclose(result.last.x, [11 / 30])


def test_zero_initial_slope_prompts_a_smaller_fit():
    # The start and the first probe at 1/4 give the same value.
    def bowl(x):
        return (x[0] - 1 / 8) ** 2

    result = run_modified_trust_region(bowl, [0.0], epsilon=0, max_evals=100)
    assert result.completed > 1
    assert result.recommended.x[0] == pytest.approx(1 / 8, abs=1e-5)


def test_tiny_decrease_keeps_the_step_but_contracts_the_radius():
    objective = CachedObjective(lambda x: -1e-6 * x[0])
    result = run_modified_trust_region(objective, [0.0], epsilon=0, max_evals=4)
    np.testing.assert_allclose(result.last.x, [1.0])
    assert objective.points[3, 0] == pytest.approx(1 + 0.7 / 4)


def test_nearly_collinear_history_triggers_a_coordinate_fit():
    objective = CachedObjective(lambda x: x.sum())
    objective([0.25, 0.0025, 0.0])
    objective([-0.25, 0.0025, 0.0])
    result = run_modified_trust_region(objective, np.zeros(3), epsilon=0, max_evals=6)

    # The budget covers the starting point and all three probes, but no trial.
    np.testing.assert_allclose(objective.points[3:], 0.25 * np.eye(3))
    assert result.completed == 0
    np.testing.assert_array_equal(result.reference.x, np.zeros(3))


def test_budget_exhausted_before_first_fit_has_no_recommendation():
    result = run_modified_trust_region(lambda x: x @ x, [1.0, 1.0], epsilon=0, max_evals=2)
    assert result.last.status == "budget"
    assert result.completed == 0
    assert result.recommended is None
    assert result.reference is None
    assert result.score is None


def test_cached_probe_and_boundary_trial_are_free():
    objective = CachedObjective(lambda x: x[0])
    for point in (-0.25, 0.25, -1.0):
        objective([point])
    result = run_modified_trust_region(objective, [0.0], epsilon=0, max_evals=5)
    assert objective.n_hits == 2
    assert objective.n_evals == 5
    np.testing.assert_allclose(result.last.x, [-1.0])


@pytest.mark.parametrize(
    "epsilon, scale, expected_score, expected_point",
    [(0.0, 1.0, 0.5, 0.25), (0.125, 1.0, 1.25, 1.0), (0.125, 2.0, 1.25, 0.25)],
)
def test_recommendation_uses_the_best_observation_inside_the_allowed_ball(
    epsilon, scale, expected_score, expected_point
):
    objective = CachedObjective(lambda x: -0.25 * x[0])
    result = run_modified_trust_region(
        objective, [0.0], epsilon=epsilon, curvature_scale=scale, max_evals=3
    )

    # The last center at 1 is best overall. When score / scale is below 1,
    # the best eligible point around the reference center is the probe at 1/4.
    assert result.score == pytest.approx(expected_score)
    np.testing.assert_allclose(result.reference.x, [0.0])
    np.testing.assert_allclose(result.last.x, [1.0])
    np.testing.assert_allclose(result.recommended.x, [expected_point])
    assert objective.n_evals == 3
    assert objective.n_hits == 0


def test_gradient_bound_for_a_quadratic_with_a_discontinuous_error():
    # The gradient of the smooth part is Hx and has Lipschitz constant 3.
    hessian = np.diag([1.0, 3.0])
    epsilon = 0.001

    def observed(x):
        error = epsilon / 2 if x[0] >= 0 else -epsilon / 2
        return 0.5 * x @ hessian @ x + error

    result = run_modified_trust_region(
        observed, [1.0, -2.0], epsilon=epsilon, curvature_scale=3.0, max_evals=90
    )

    assert np.linalg.norm(hessian @ result.reference.x) <= result.score
    assert np.linalg.norm(hessian @ result.recommended.x) <= 2 * result.score


@pytest.mark.parametrize("epsilon, scale", [(-1, 1), (np.inf, 1), (0, 0), (0, np.nan)])
def test_invalid_error_width_or_curvature_scale_is_rejected(epsilon, scale):
    with pytest.raises(ValueError):
        run_modified_trust_region(
            lambda x: x[0], [0.0], epsilon=epsilon, curvature_scale=scale, max_evals=3
        )
