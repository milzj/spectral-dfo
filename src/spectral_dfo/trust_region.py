"""First-order spectral trust regions with weighted reuse of nearby observations."""

import numpy as np
from spectraldesign import compute_spectral_design_auto

from .objective import BudgetReached, CachedObjective, Result, prepare


def _fit(objective: CachedObjective, x, fx, delta, *, safeguard=False):
    """Fit a weighted slope and find the best sample. Optionally bound the design factor."""
    offsets = (objective.points - x) / delta
    norm_sq = np.einsum("ij,ij->i", offsets, offsets)
    nearby = (norm_sq > 0) & (norm_sq <= 9) & np.isfinite(objective.values)
    u = offsets[nearby]
    weights = 2.0 / (1.0 + norm_sq[nearby])
    weighted = weights[:, None] * u
    old_points = objective.points[nearby]
    old_values = objective.values[nearby]

    d = x.size
    if len(u):
        k = max(1, d // 2, d - int(np.linalg.matrix_rank(u.T)))
        design = compute_spectral_design_auto(X0=weighted.T, k=k, fewest_distinct_points=False)
        directions = design.X.T
    else:
        directions = np.eye(d)

    # For the modified solver, bound sqrt(number of rows / smallest eigenvalue)
    # by 2 sqrt(d). Check before sampling so discarded probes cost nothing.
    quality = None
    if safeguard:
        quality = np.sqrt(d)
        if len(u):
            gram = weighted.T @ weighted + directions.T @ directions
            smallest = np.linalg.eigvalsh(gram)[0]
            count = len(u) + len(directions)
            if smallest >= count / (4 * d):
                quality = np.sqrt(count / smallest)
            else:
                # Discard the prior for this fit only. Leave the cache intact.
                weighted, weights = weighted[:0], weights[:0]
                u, old_points, old_values = u[:0], old_points[:0], old_values[:0]
                directions = np.eye(d)

    # A cached probe supplies its prescribed row even though it adds no history entry.
    probes = x + delta * directions
    values = np.empty(len(probes))
    for i, point in enumerate(probes):
        if not np.isfinite(point).all():
            return None
        values[i] = objective(point)
        if not np.isfinite(values[i]):
            return None

    matrix = np.vstack((weighted, directions))
    rhs = np.concatenate((weights * (old_values - fx), values - fx))
    if not np.isfinite(rhs).all():
        return None
    slope = np.linalg.lstsq(matrix, rhs, rcond=1e-12)[0] / delta
    candidates = np.concatenate((old_values, values))
    j = np.argmin(candidates)
    best = old_points[j] if j < len(u) else probes[j - len(u)]
    return slope, best, candidates[j], quality


def run_trust_region(f, x0, *, max_evals: int) -> Result:
    """Minimize a deterministic scalar objective using a weighted first-order model.

    A callable gets its own evaluation table. A supplied CachedObjective keeps its
    earlier observations. Only distinct objective evaluations consume the budget.
    The reported point is the last accepted center, including on a partial step.
    """
    objective, x = prepare(f, x0, max_evals)
    fx = objective(x)
    if not np.isfinite(fx):
        return objective.result(x, fx, "nonfinite_start")

    scale = max(1.0, np.linalg.norm(x, ord=np.inf))
    radius = max(1.0, 0.1 * scale)
    rejected = 0
    # Every accepted step strictly lowers the value. Cache-only rejections are bounded.
    while not objective.exhausted:
        floor = np.sqrt(np.finfo(float).eps) * max(1.0, np.linalg.norm(x, ord=np.inf))
        delta = max(floor, radius / 4)
        try:
            model = _fit(objective, x, fx, delta)
            if model is None:
                return objective.result(x, fx, "invalid_model")
            gradient, sample, sample_value, _ = model
            norm = np.linalg.norm(gradient)
            if not np.isfinite(norm):
                return objective.result(x, fx, "invalid_model")
            if norm == 0:
                return objective.result(x, fx, "stationary")

            step = -(radius / norm) * gradient
            trial = x + step
            trial_value = objective(trial) if np.isfinite(trial).all() else np.inf
        except BudgetReached:
            return objective.result(x, fx, "budget")

        if not np.isfinite(trial_value):
            trial_value = np.inf
        recover = sample_value < min(fx, trial_value) and np.linalg.norm(sample - x) <= radius * (
            1 + 1e-10
        )
        if recover:
            trial, trial_value = sample, sample_value
            step = trial - x

        predicted = -step @ gradient
        decrease = fx - trial_value
        if decrease > 0 and (recover or decrease >= 0.05 * max(0.0, predicted)):
            x, fx = trial, trial_value
            rejected = 0
            if np.linalg.norm(step) >= 0.8 * radius and decrease >= 0.75 * max(0.0, predicted):
                radius = min(2 * radius, 1e6 * scale)
            elif decrease < 0.25 * predicted:
                radius *= 0.5
        else:
            radius *= 0.5
            rejected += 1
            if rejected >= 12:
                return objective.result(x, fx, "stalled")
        radius = max(radius, 0.1 * floor)

    return objective.result(x, fx, "budget")
