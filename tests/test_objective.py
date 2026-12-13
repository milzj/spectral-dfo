"""Each point costs one call, regardless of how often a solver asks for it."""

import numpy as np
import pytest

from spectral_dfo import BudgetReached, CachedObjective, run_dfd


def test_a_revisit_is_free_even_after_exhausting_the_budget():
    calls = []

    def quadratic(x):
        calls.append(x[0])
        return x[0] ** 2

    objective = CachedObjective(quadratic, max_evals=2)
    assert objective([3]) == 9
    assert objective([4]) == 16
    assert objective([3]) == 9
    with pytest.raises(BudgetReached):
        objective([5])
    assert calls == [3, 4]
    assert objective.n_hits == 1
    assert objective.n_evals == 2


def test_exact_coordinates_ignore_signed_zero_and_keep_adjacent_floats():
    objective = CachedObjective(lambda x: x[1])
    adjacent = np.nextafter(1.0, 2.0)
    assert objective([-0.0, 1.0]) == 1.0
    assert objective([0.0, 1.0]) == 1.0
    assert objective([0.0, adjacent]) == adjacent
    assert objective.n_evals == 2
    assert objective.n_hits == 1


def test_two_distinct_points_on_one_rounding_plateau_cost_two_calls():
    objective = CachedObjective(lambda x: round(x[0]))
    assert objective([0.15]) == objective([0.16]) == 0
    assert objective.n_evals == 2


def test_reusing_a_mutable_array_cannot_change_saved_points():
    x = np.array([1.0, 0.0, 2.0, 0.0])
    objective = CachedObjective(np.sum)
    assert objective(x[::2]) == 3
    x[0] = 8
    assert objective(x[::2]) == 10
    assert objective([1.0, 2.0]) == 3
    np.testing.assert_array_equal(objective.points, [[1, 2], [8, 2]])
    np.testing.assert_array_equal(objective.values, [3, 10])
    with pytest.raises(ValueError):
        objective.values[0] = 20


def test_table_growth_preserves_old_observations():
    objective = CachedObjective(lambda x: x[0] ** 2)
    for k in range(100):
        objective([k])
    for k in reversed(range(100)):
        assert objective([k]) == k**2
    assert objective.n_evals == objective.n_hits == 100


def test_failed_call_does_not_insert_a_value():
    def invalid(x):
        raise ArithmeticError("undefined")

    objective = CachedObjective(invalid)
    with pytest.raises(ArithmeticError, match="undefined"):
        objective([4.0])
    assert objective.n_evals == 0


def test_supplied_table_keeps_the_cost_of_the_start():
    objective = CachedObjective(np.sum)
    objective([2])
    result = run_dfd(objective, [2], max_evals=1, xi_f=0.01)
    assert result.n_evals == result.n_hits == 1
    assert result.fun == 2.0


def test_distinct_objectives_do_not_share_observations():
    positive = CachedObjective(lambda x: 1)
    negative = CachedObjective(lambda x: -1)
    assert positive([0]) == 1
    assert negative([0]) == -1
    assert positive.n_evals == negative.n_evals == 1


def test_invalid_points_do_not_consume_budget():
    objective = CachedObjective(np.sum)
    objective([0.0])
    for x in ([], [np.inf], [np.nan], [[1]], [1, 2]):
        with pytest.raises(ValueError):
            objective(x)
    assert objective.n_evals == 1
