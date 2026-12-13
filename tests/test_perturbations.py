"""Small examples of the five deterministic perturbations."""

import math

import numpy as np
import pytest

from spectral_dfo.perturbations import MODELS, _sign, observe


def test_more_wild_at_the_origin():
    # q = 0.1, so q (4q² − 3) = −0.296.
    assert observe([0, 0], 1, "wild", epsilon=2) == pytest.approx(0.704)


def test_sign_chooses_the_positive_side_at_zero():
    assert _sign(0) == 1
    assert observe([0, 0], 1, "sign", epsilon=2) == 0


@pytest.mark.parametrize("value, expected", [(0.5, 0), (1.5, 2), (-0.5, 0), (-1.5, -2)])
def test_rounding_breaks_ties_toward_the_even_integer(value, expected):
    assert observe([0], value, "round", epsilon=1) == expected


def test_rounding_uses_the_width_as_the_spacing():
    assert observe([0], 0.26, "round", epsilon=0.1) == pytest.approx(0.3)


def test_radial_sine_uses_the_euclidean_norm():
    # The length of (3, 4) is 5, so the sine argument is 500.
    assert observe([3, 4], 0, "radial", epsilon=2) == pytest.approx(math.sin(500))


def test_directional_sine_alternates_signs_and_normalizes_the_direction():
    # The projection on (1, -1, 1, -1) / 2 is 1.
    assert observe([2, 1, 4, 3], 0, "plane", epsilon=2) == pytest.approx(math.sin(100))


@pytest.mark.parametrize("model", MODELS)
def test_repeat_observations_are_identical_and_within_half_the_width(model):
    y = np.array([0.27, -0.32])
    value = observe(y, 1.3, model, epsilon=0.5)
    assert value == observe(y.copy(), 1.3, model, epsilon=0.5)
    assert abs(value - 1.3) <= 0.25
