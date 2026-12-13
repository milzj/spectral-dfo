"""Spectral trust regions with safeguarded conjugate directions and a short retry."""

from dataclasses import dataclass

import numpy as np

from .objective import BudgetReached, Result, prepare
from .trust_region import _fit


@dataclass
class ModifiedTRResult:
    """The recommendation, its reference center and the last accepted center.

    The score belongs to the reference fit. Completed counts radius updates,
    including contractions on a zero slope. If no fit finished, only last and
    completed are available. The stopping reason is always in last.status.
    """

    recommended: Result | None
    reference: Result | None
    last: Result
    score: float | None
    completed: int


def _boundary_step(gradient, radius, last_step, last_gradient):
    """Try a positive Hestenes–Stiefel update, retaining at least 10% of Cauchy decrease."""
    norm = np.linalg.norm(gradient)
    if last_step is not None:
        change = gradient - last_gradient
        curvature = last_step @ change
        if curvature > 0:
            beta = max(0.0, (gradient @ change) / curvature)
            direction = -gradient + beta * last_step
            size = np.linalg.norm(direction)
            if -direction @ gradient > 0.1 * norm * size:
                return (radius / size) * direction
    return -(radius / norm) * gradient


def _trial(objective, x, fx, gradient, step):
    """Retry a failed boundary trial once along the same direction."""
    trial = x + step
    value = objective(trial) if np.isfinite(trial).all() else np.inf
    if not np.isfinite(value):
        return trial, np.inf, step
    if value >= fx:
        # Fit a quadratic to the center value, directional slope and trial value.
        predicted = -step @ gradient
        fraction = max(0.1, 0.5 * predicted / (predicted + (value - fx)))
        short = x + fraction * step
        short_value = objective(short)
        if np.isfinite(short_value) and short_value < value:
            return short, short_value, fraction * step
    return trial, value, step


def run_modified_trust_region(
    f, x0, *, epsilon: float, max_evals: int, curvature_scale: float = 1.0
) -> ModifiedTRResult:
    """Minimize a deterministically perturbed objective using weighted spectral fits.

    epsilon bounds the absolute error in a difference of observations. Use zero
    for exact values. curvature_scale is a positive reference scale and need
    not be a known Lipschitz bound. The score alone does not certify accuracy.

    Each complete fit can supply the reference center, even when a later trial
    exceeds the budget. Return the lowest observation within score / curvature_scale
    of that center, preferring the reference center on ties. Selection uses
    only cached values and never changes the trial sequence.
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be nonnegative and finite")
    if not np.isfinite(curvature_scale) or curvature_scale <= 0:
        raise ValueError("curvature_scale must be positive and finite")

    objective, x = prepare(f, x0, max_evals)
    fx = objective(x)
    best_fit = None
    completed = 0

    def finish(status):
        last = objective.result(x, fx, status)
        if best_fit is None:
            return ModifiedTRResult(None, None, last, None, completed)

        score, center, value = best_fit
        reference = objective.result(center, value, status)
        distance = np.linalg.norm(objective.points - center, axis=1)
        eligible = (distance <= score / curvature_scale) & np.isfinite(objective.values)
        index = np.argmin(np.where(eligible, objective.values, np.inf))
        chosen = reference
        if objective.values[index] < value:
            chosen = objective.result(objective.points[index], objective.values[index], status)
        return ModifiedTRResult(chosen, reference, last, float(score), completed)

    if not np.isfinite(fx):
        return finish("nonfinite_start")

    scale = max(1.0, np.linalg.norm(x, ord=np.inf))
    radius = max(1.0, 0.1 * scale)
    shrink = 0.7
    last_gradient, last_step = None, None
    while not objective.exhausted:
        delta = radius / 4
        if delta < np.sqrt(np.finfo(float).eps) * max(1.0, np.linalg.norm(x, ord=np.inf)):
            return finish("precision")
        try:
            model = _fit(objective, x, fx, delta, safeguard=True)
            if model is None:
                return finish("invalid_model")
            gradient, sample, sample_value, quality = model
            norm = np.linalg.norm(gradient)
            if not np.isfinite(norm):
                return finish("invalid_model")

            # Balance the Taylor error and the error in differences at this radius.
            score = norm + quality * max(curvature_scale * delta, 2 * epsilon / delta)
            if best_fit is None or score <= best_fit[0]:
                best_fit = (score, x.copy(), fx)
            if norm == 0:
                completed += 1
                radius *= shrink
                continue

            step = _boundary_step(gradient, radius, last_step, last_gradient)
            trial, value, step = _trial(objective, x, fx, gradient, step)
        except BudgetReached:
            return finish("budget")

        # A better observation used in the fit can replace either trial.
        recover = sample_value < min(fx, value) and np.linalg.norm(sample - x) <= radius * (
            1 + 1e-10
        )
        if recover:
            trial, value, step = sample, sample_value, sample - x

        completed += 1
        predicted = -step @ gradient
        decrease = fx - value
        if decrease > 0 and (recover or decrease >= 0.05 * max(0.0, predicted)):
            last_step, last_gradient = step, gradient
            x, fx = trial, value
            # Keep the accepted point even when progress is too small for this radius.
            if decrease < 1e-4 * radius**2:
                radius *= shrink
            elif np.linalg.norm(step) >= 0.8 * radius and decrease >= 0.75 * max(0.0, predicted):
                radius = min(2 * radius, 1e6 * scale)
            elif decrease < 0.25 * predicted:
                radius *= shrink
        else:
            radius *= shrink

    return finish("budget")
