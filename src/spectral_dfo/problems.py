"""Smooth Moré–Wild problems in the order of BenDFO/data/dfo.dat."""

import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np


@dataclass
class MoreWildProblem:
    name: str
    nprob: int
    n: int
    m: int
    factor_kind: int
    x0: np.ndarray
    f: Callable[[np.ndarray], float]


def load_problems(
    subset: list[tuple[int, int, int, int]] | None = None,
) -> Iterator[MoreWildProblem]:
    """Yield the 53 smooth starts or selected (problem, d, m, scale flag) rows."""
    default = Path(__file__).resolve().parents[2] / "scripts" / "BenDFO" / "py"
    source = Path(os.environ.get("BENDFO_PY", default)).resolve()
    if not (source / "calfun.py").is_file():
        raise FileNotFoundError("Run bash scripts/setup.sh or set BENDFO_PY to BenDFO/py")
    # BenDFO imports its sibling modules by name.
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from calfun import calfun
    from dfoxs import dfoxs

    if subset is None:
        subset = np.loadtxt(source.parent / "data" / "dfo.dat", dtype=int).tolist()
        if len(subset) != 53:
            raise ValueError("Expected the 53 rows of the BenDFO test set")

    for nprob, n, m, kind in subset:
        factor = 10.0 if kind else 1.0
        x0 = np.asarray(dfoxs(n, nprob, factor), dtype=float).reshape(-1)
        smooth = partial(calfun, m=m, nprob=nprob, probtype="smooth", noise_level=0, num_outs=1)
        name = f"MW{nprob:02d}_n{n}_f{kind}"
        yield MoreWildProblem(name, nprob, n, m, kind, x0, smooth)
