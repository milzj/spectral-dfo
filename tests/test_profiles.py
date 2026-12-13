"""The data profile counts all cases and uses only real evaluations."""

import numpy as np
import pytest

from scripts.run_benchmark import run_benchmark
from spectral_dfo import load_problems
from spectral_dfo.profiles import data_profile, first_hits


def test_all_three_methods_have_the_same_target():
    histories = {
        "spectral": np.array([10, 7, 0]),
        "coordinate": np.array([10, 6, 5, 3]),
        "forward": np.array([10, 9, 6]),
    }
    # The best value is 0. Half of the possible reduction requires a value <= 5.
    assert first_hits(histories, tau=0.5) == {
        "spectral": 3,
        "coordinate": 3,
        "forward": None,
    }


def test_no_improvement_means_the_start_already_meets_the_target():
    histories = {"first": np.array([0.7, 1.2]), "second": np.array([0.7])}
    assert first_hits(histories, tau=0.01) == {"first": 1, "second": 1}


def test_nonfinite_values_count_as_evaluations_but_cannot_solve_a_case():
    histories = {"first": np.array([8, -np.inf, np.nan, 0]), "second": np.array([8, 4])}
    assert first_hits(histories, tau=0.1) == {"first": 4, "second": None}


def test_profile_steps_at_exact_hit_times_and_includes_unsolved_cases():
    hits = {"first": [1 / 3, 1 / 3, np.inf], "second": [1.5, 50, np.inf]}
    grid, curves = data_profile(hits)
    np.testing.assert_array_equal(grid, [0, 1 / 3, 1.5, 50])
    np.testing.assert_allclose(curves["first"], [0, 2 / 3, 2 / 3, 2 / 3])
    np.testing.assert_allclose(curves["second"], [0, 0, 1 / 3, 2 / 3])


@pytest.mark.integration
def test_benchmark_writes_six_data_profiles(tmp_path):
    rosenbrock = next(p for p in load_problems() if p.nprob == 4)
    output = tmp_path / "output"
    run_benchmark([rosenbrock], output)

    expected = {
        output / f"epsilon-{width}" / f"data_profile_tau{tau}.pdf"
        for width in ("1e-1", "1e-2", "1e-3")
        for tau in ("1e-1", "1e-2")
    }
    assert {p for p in output.rglob("*") if p.is_file()} == expected
    for pdf in expected:
        assert pdf.read_bytes().startswith(b"%PDF-")
