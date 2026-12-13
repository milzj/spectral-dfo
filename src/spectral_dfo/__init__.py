"""Deterministic derivative-free optimization with spectral designs."""

from .dfd import run_dfd
from .objective import BudgetReached, CachedObjective, Result
from .pdfo_runner import run_pdfo
from .problems import MoreWildProblem, load_problems
from .trust_region import run_trust_region

__all__ = [
    "BudgetReached",
    "CachedObjective",
    "MoreWildProblem",
    "Result",
    "load_problems",
    "run_dfd",
    "run_pdfo",
    "run_trust_region",
]

__version__ = "5.0.0"
