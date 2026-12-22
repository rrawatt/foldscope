"""Numerical boundary for class probabilities from mixed-precision estimators."""

from typing import Any

import numpy as np

from .base import ContractError


def probability_matrix(values: Any, rows: int, classes: int) -> np.ndarray:
    """Validate first, then correct small row-sum errors in float64 without mutating input."""
    p = np.asarray(values, dtype=np.float64)
    if p.ndim == 1 and classes == 2:
        p = np.column_stack([1.0 - p, p])
    if p.shape != (rows, classes) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ContractError(
            "Invalid class probabilities. Check shape, finiteness and [0, 1] bounds."
        )
    totals = p.sum(axis=1, keepdims=True)
    # Float32 softmax outputs can differ from one by several units of roundoff.
    # Casting alone preserves that error while tightening sklearn's log-loss tolerance.
    if np.any(np.abs(totals - 1.0) > 1e-6):
        raise ContractError("Invalid class probabilities. Each row must sum to one within 1e-6.")
    return p / totals
