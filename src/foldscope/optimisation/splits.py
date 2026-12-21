from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from ..core.base import ContractError
from ..core.data import target


@dataclass(frozen=True)
class WalkForward:
    initial: int
    horizon: int = 1
    purge: int = 0
    window: int | None = None

    def split(self, X: pd.DataFrame, y: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if not X.index.is_monotonic_increasing or not X.index.is_unique:
            raise ContractError("Chronological index required")
        if (
            min(self.initial, self.horizon) < 1
            or self.purge < 0
            or (self.window is not None and self.window < 1)
            or self.initial + self.purge + self.horizon > len(X)
        ):
            raise ContractError("Invalid walk-forward geometry")
        for stop in range(self.initial, len(X) - self.purge - self.horizon + 1, self.horizon):
            start = max(0, stop - self.window) if self.window else 0
            yield (
                np.arange(start, stop),
                np.arange(stop + self.purge, stop + self.purge + self.horizon),
            )


def folds(
    X: pd.DataFrame, y: Any, task: str, cv: Any = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = target(X, y)
    if task not in ("classification", "regression"):
        raise ContractError(task)
    if isinstance(cv, int):
        if task == "classification" and pd.Series(labels).value_counts().min() < cv:
            raise ContractError("Insufficient class support per fold")
        cv = (StratifiedKFold if task == "classification" else KFold)(
            cv, shuffle=True, random_state=seed
        )
    pairs = list(cv.split(X, labels))
    if not pairs:
        raise ContractError("No validation folds")
    for a, b in pairs:
        if (
            not len(a)
            or not len(b)
            or np.intersect1d(a, b).size
            or any(np.min(i) < 0 or np.max(i) >= len(X) or len(set(i)) != len(i) for i in (a, b))
        ):
            raise ContractError("Invalid or overlapping fold")
    return pairs
