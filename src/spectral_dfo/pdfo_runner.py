"""Optional BOBYQA solver via the Python interface to PDFO."""

from operator import index

import numpy as np


def run_pdfo(f, x0, *, max_evals: int):
    """Run BOBYQA and return PDFO's native result, including status and nfev."""
    try:
        from pdfo import pdfo
    except ModuleNotFoundError as exc:
        if exc.name != "pdfo":
            raise
        raise ImportError("BOBYQA requires the spectral-dfo[bobyqa] extra.") from exc

    x = np.asarray(x0, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("x0 must be a nonempty finite vector")
    # PDFO otherwise silently increases an undersized evaluation budget.
    if index(max_evals) < 2 * x.size + 2:
        raise ValueError("BOBYQA needs max_evals >= 2*d + 2 for its default interpolation set")
    return pdfo(f, x, method="bobyqa", options={"maxfev": int(max_evals), "quiet": True})
