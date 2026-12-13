"""First attainment of Moré–Wild targets and exact data profiles."""

from collections.abc import Mapping, Sequence

import numpy as np


def first_hits(histories: Mapping[str, np.ndarray], tau: float) -> dict[str, int | None]:
    """Score one case against the best true value across its three DFD runs.

    Each array contains the smooth objective at every charged evaluation,
    starting at the common initial point. A miss is recorded as None.
    """
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between zero and one")
    finite = {m: np.where(np.isfinite(g), g, np.inf) for m, g in histories.items()}
    start = next(iter(finite.values()))[0]
    if not np.isfinite(start) or any(g[0] != start for g in finite.values()):
        raise ValueError("All runs must have the same finite starting value")

    best = min(g.min() for g in finite.values())
    target = start if start == best else tau * start + (1 - tau) * best
    hits = {}
    for method, values in finite.items():
        indices = np.flatnonzero(values <= target)
        hits[method] = int(indices[0]) + 1 if indices.size else None
    return hits


def data_profile(
    normalized_hits: Mapping[str, Sequence[float]], max_budget: float = 50
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute the solved fraction at every jump, including the budget endpoint.

    Supply the first hit divided by d + 1 for each case, or infinity for a miss.
    """
    times = {m: np.sort(hits) for m, hits in normalized_hits.items()}
    counts = {len(t) for t in times.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("Each method must report the same nonzero number of cases")
    jumps = [t[t <= max_budget] for t in times.values()]
    grid = np.unique(np.concatenate(([0, max_budget], *jumps)))
    fractions = {
        method: np.searchsorted(t, grid, side="right") / len(t) for method, t in times.items()
    }
    return grid, fractions
