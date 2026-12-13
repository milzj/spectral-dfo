"""BenDFO supplies the unperturbed functions and the starting points."""

import numpy as np
import pytest

from spectral_dfo import load_problems

pytestmark = pytest.mark.integration


def test_all_53_starts_have_finite_smooth_values():
    problems = list(load_problems())
    assert len(problems) == 53
    assert {problem.nprob for problem in problems} == set(range(1, 23))
    for problem in problems:
        assert problem.x0.shape == (problem.n,)
        assert np.isfinite(problem.f(problem.x0)), problem.name


def test_rosenbrock_has_standard_and_tenfold_starts():
    standard, scaled = [p for p in load_problems() if p.nprob == 4]
    np.testing.assert_allclose(standard.x0, [-1.2, 1.0])
    np.testing.assert_allclose(scaled.x0, 10 * standard.x0)
    assert standard.f(standard.x0) == pytest.approx(24.2)
    assert scaled.f(np.ones(2)) == 0
