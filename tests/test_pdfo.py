"""BOBYQA is optional and independent of the DFD benchmark."""

import sys

import numpy as np
import pytest

from spectral_dfo import run_pdfo


def test_missing_pdfo_explains_which_extra_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "pdfo", None)
    with pytest.raises(ImportError, match="bobyqa"):
        run_pdfo(np.sum, [1, 2], max_evals=20)


def test_bobyqa_reports_the_real_call_count_and_termination():
    pytest.importorskip("pdfo")
    visits = []

    def sphere(x):
        visits.append(x.copy())
        return x @ x

    result = run_pdfo(sphere, [1, 2], max_evals=20)
    assert result.method.lower() == "bobyqa"
    assert result.nfev == len(visits) <= 20
    assert result.status in (0, 3)
    assert result.fun < 1e-8
