"""One exact point-to-value table per deterministic optimization run."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import index

import numpy as np


class BudgetReached(Exception):
    """A previously unseen point would exceed the evaluation budget."""


@dataclass
class Result:
    """Accepted point, observed objective, evaluation counts and stopping reason."""

    x: np.ndarray
    fun: float
    n_evals: int
    n_hits: int
    status: str


def _budget(limit):
    if isinstance(limit, bool) or index(limit) < 1:
        raise ValueError("max_evals must be a positive integer")
    return index(limit)


def _vector(x):
    point = np.asarray(x, dtype=float)
    if point.ndim != 1 or not point.size:
        raise ValueError("expected a nonempty vector of finite coordinates")
    return point


class CachedObjective:
    """Memoize a deterministic scalar function at exact float64 coordinates.

    Supply one instance per objective and run. A dictionary maps each coordinate
    key to its row in the evaluation history. Lookup takes O(d) work to form and
    hash the key and expected constant time in the number of stored points.
    Hits remain available when the budget is exhausted. Repeated requests add
    neither an evaluation nor an extra row to the history.
    """

    def __init__(self, f: Callable, *, max_evals: int | None = None):
        if not callable(f):
            raise TypeError("the objective must be callable")
        self._f = f
        self._limit = None if max_evals is None else _budget(max_evals)
        self._rows: dict[bytes, int] = {}
        self._points = np.empty((0, 0))
        self._values = np.empty(0)
        self.n_hits = 0

    @property
    def n_evals(self) -> int:
        return len(self._rows)

    @property
    def exhausted(self) -> bool:
        return self._limit is not None and self.n_evals >= self._limit

    @property
    def points(self) -> np.ndarray:
        """Distinct evaluation sites in first-visit order."""
        view = self._points[: self.n_evals]
        view.flags.writeable = False
        return view

    @property
    def values(self) -> np.ndarray:
        """Observed values in the same order as points."""
        view = self._values[: self.n_evals]
        view.flags.writeable = False
        return view

    def __call__(self, x) -> float:
        point = _vector(x)
        if self._rows and point.size != self._points.shape[1]:
            raise ValueError("point dimension changed during this run")
        # Adding zero canonicalizes signed zeros without rounding nearby points.
        key = (point + 0.0).tobytes()
        row = self._rows.get(key)
        if row is not None:
            self.n_hits += 1
            return float(self._values[row])
        if not np.isfinite(point).all():
            raise ValueError("expected finite coordinates")
        if self.exhausted:
            raise BudgetReached("no evaluations remain for a new point")

        row = self.n_evals
        if row == len(self._values):
            # Geometric growth keeps appending amortized O(d), even without a limit.
            size = max(8, 2 * row)
            points = np.empty((size, point.size))
            values = np.empty(size)
            if row:
                points[:row] = self._points
                values[:row] = self._values
            self._points, self._values = points, values

        self._points[row] = point
        value = float(self._f(point.copy()))
        self._values[row] = value
        self._rows[key] = row
        return value

    def result(self, x, fx, status) -> Result:
        return Result(x.copy(), float(fx), self.n_evals, self.n_hits, status)


def prepare(f, x0, max_evals):
    """Share a supplied table, including its earlier calls, or create a fresh one."""
    limit = _budget(max_evals)
    x = _vector(x0).copy()
    if isinstance(f, CachedObjective):
        if f._limit is not None and f._limit != limit:
            raise ValueError("the supplied cache and solver must use the same max_evals")
        if f.n_evals > limit:
            raise ValueError("the supplied history already exceeds max_evals")
        if f.n_evals == limit and (x + 0.0).tobytes() not in f._rows:
            raise ValueError("max_evals is exhausted before evaluating x0")
        f._limit = limit
        return f, x
    return CachedObjective(f, max_evals=limit), x
