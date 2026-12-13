"""DFD with forward differences or unweighted regression on deterministic data."""

import math

import numpy as np
from spectraldesign import compute_spectral_design_auto

from .objective import BudgetReached, CachedObjective, Result, prepare

# Try the current L, then L/2, 2L, L/4, 4L, ... through index 30.
_TRIAL_INDICES = (0,) + tuple(i for j in range(1, 31) for i in (-j, j))


def _prior(objective: CachedObjective, x, delta):
    """Select up to 25 nearby, finite observations, excluding the center."""
    if objective.n_evals < x.size + 1:
        return np.empty((x.size, 0)), np.empty(0)

    offsets = objective.points - x
    # A huge rejected trial can overflow its squared distance. It is outside the ball.
    with np.errstate(over="ignore"):
        distances = np.linalg.norm(offsets, axis=1)
    values = objective.values
    keep = np.flatnonzero((distances > 0) & (distances <= 2 * delta) & np.isfinite(values))
    if keep.size > 25:
        # Equal distances are resolved in evaluation order.
        keep = keep[np.argsort(distances[keep], kind="stable")[:25]]
    return (offsets[keep] / delta).T, values[keep]


def _directions(prior, estimator):
    d, q = prior.shape
    k = max(1, d // 2, d - int(np.linalg.matrix_rank(prior))) if q else d
    if estimator == "coordinate":
        return np.eye(d, k)
    if q:
        return compute_spectral_design_auto(X0=prior, k=k, fewest_distinct_points=False).X
    return compute_spectral_design_auto(d=d, k=k, fewest_distinct_points=False).X


def _gradient(objective: CachedObjective, x, fx, delta, estimator):
    if estimator == "forward":
        gradient = np.empty(x.size)
        for i in range(x.size):
            probe = x.copy()
            probe[i] += delta
            if not np.isfinite(probe[i]):
                return None
            value = objective(probe)
            if not np.isfinite(value):
                return None
            gradient[i] = (value - fx) / delta
        return gradient

    prior, values = _prior(objective, x, delta)
    directions = _directions(prior, estimator)
    # A repeated probe still contributes its prescribed row to this fit.
    # Only a new point is appended to the objective's history.
    probes = x + delta * directions.T
    if not np.isfinite(probes).all():
        return None
    observations = np.array([objective(point) for point in probes])
    finite = np.isfinite(observations)
    if not finite.any():
        return None
    design = np.vstack((prior.T, directions.T[finite]))
    rhs = np.concatenate((values, observations[finite])) - fx
    # lstsq returns the minimum-norm solution for rank-deficient coordinate fits.
    return np.linalg.lstsq(delta * design, rhs, rcond=None)[0]


def _line_search(objective, x, fx, lipschitz, xi_f, estimator):
    for i in _TRIAL_INDICES:
        trial_lipschitz = lipschitz * 2.0**i
        if not 0 < trial_lipschitz < math.inf:
            continue
        delta = math.sqrt(4.0 * xi_f / trial_lipschitz)
        if not 0 < delta < math.inf:
            continue
        gradient = _gradient(objective, x, fx, delta, estimator)
        if objective.exhausted:
            raise BudgetReached
        if gradient is None or not np.isfinite(gradient).all():
            continue
        step = 1.0 / trial_lipschitz
        trial = x - step * gradient
        if not np.isfinite(trial).all():
            continue
        value = objective(trial)
        if np.isfinite(value) and value <= fx - ((step / 9.0) * gradient) @ gradient:
            return trial, value, trial_lipschitz
    return None


def run_dfd(f, x0, *, xi_f, max_evals, estimator="spectral") -> Result:
    """Minimize a deterministic callable using DFD with an initial L of dimension d.

    Pass the per-value absolute error bound as xi_f. Choose "spectral" or
    "coordinate" for regression, or "forward" for forward differences.
    Only distinct points count against max_evals. The returned point is the
    last accepted iterate, including when a probe exhausts the budget.
    """
    if estimator not in ("spectral", "coordinate", "forward"):
        raise ValueError("estimator must be 'spectral', 'coordinate', or 'forward'")
    xi_f = float(xi_f)
    if not 0 < xi_f < math.inf:
        raise ValueError("xi_f must be finite and positive")

    objective, x = prepare(f, x0, max_evals)
    fx = objective(x)
    if not np.isfinite(fx):
        return objective.result(x, fx, "nonfinite_start")
    lipschitz = float(x.size)

    # With rounding, a zero gradient can lead back to the same center and L.
    # A state can only repeat while the table of available points is unchanged.
    states = set()
    while not objective.exhausted:
        state = (tuple(x), lipschitz)
        if state in states:
            return objective.result(x, fx, "cycle")
        states.add(state)
        previous_count = objective.n_evals
        try:
            accepted = _line_search(objective, x, fx, lipschitz, xi_f, estimator)
        except BudgetReached:
            break
        if accepted is None:
            return objective.result(x, fx, "line_search")
        x, fx, lipschitz = accepted
        if objective.n_evals > previous_count:
            states.clear()

    return objective.result(x, fx, "budget")
