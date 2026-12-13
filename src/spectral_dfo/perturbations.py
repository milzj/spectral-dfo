"""The five deterministic observations for the DFD experiments in Section 4.2."""

import math

import numpy as np

MODELS = ("wild", "sign", "round", "radial", "plane")


def _radius(y):
    # In rejected trials the sum of squares can overflow even if the norm is finite.
    with np.errstate(over="ignore"):
        radius = np.linalg.norm(y)
    return radius if np.isfinite(radius) else math.hypot(*y)


def _wild(y):
    """Oscillatory factor of Moré and Wild (2009), Eqs. (4.3) and (4.4)."""
    q = 0.9 * np.sin(100 * np.linalg.norm(y, 1)) * np.cos(100 * np.linalg.norm(y, np.inf))
    q += 0.1 * np.cos(_radius(y))
    return q * (4 * q**2 - 3)


def _sign(value):
    return 1.0 if value >= 0 else -1.0


def observe(y, g_y: float, model: str, epsilon: float) -> float:
    """Return the perturbed value at y using one already computed smooth value.

    epsilon is the bound on errors in differences. Each individual value
    has error at most epsilon / 2, up to floating-point rounding.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown perturbation {model!r}. Choose from {MODELS}.")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a nonempty vector")
    if not math.isfinite(g_y):
        return g_y

    if model == "round":
        # Round the objective itself, with ties to the nearest even integer.
        ratio = float(g_y) / float(epsilon)
        return float(epsilon * np.rint(ratio)) if math.isfinite(ratio) else g_y
    if model == "radial":
        # Irwin et al. (2023), Eq. (3), with frequency 100.
        wave = np.sin(100 * _radius(y))
    elif model == "plane":
        v = (1.0 - 2.0 * (np.arange(y.size) % 2)) / np.sqrt(y.size)
        wave = np.sin(100 * (v @ y))
    else:
        wave = _wild(y)
        if model == "sign":
            wave = _sign(wave)
    return float(g_y + (epsilon / 2) * wave)
