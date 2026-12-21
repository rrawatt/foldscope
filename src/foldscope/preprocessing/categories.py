from typing import Any, Self

import numpy as np
import pandas as pd

from ..core.base import ContractError, Transform
from ..core.data import Schema, target


class OrderedEncoder(Transform):
    """CatBoost-style ordered target means with a fixed, label-independent prior."""

    def __init__(self, columns: list[str], prior: float = 0.5, strength: float = 1.0):
        self.columns = columns
        self.prior = prior
        self.strength = strength

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(X)
        if self.strength <= 0 or X[self.columns].isna().any().any():
            raise ContractError("Positive smoothing and complete categories required")
        labels = pd.Series(target(X, y), index=X.index, dtype=float)
        self.maps_ = {}
        for key in self.columns:
            groups = labels.groupby(X[key], observed=True)
            self.maps_[key] = (groups.sum() + self.strength * self.prior) / (
                groups.size() + self.strength
            )
        self.output_columns_ = X.columns
        self.ready_ = True
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **params: Any) -> pd.DataFrame:
        self.fit(X, y)
        result = X.copy()
        labels = pd.Series(np.asarray(y), index=X.index, dtype=float)
        for key in self.columns:
            groups = labels.groupby(X[key], observed=True)
            previous = groups.cumsum().groupby(X[key], observed=True).shift(fill_value=0)
            result[key] = (previous + self.strength * self.prior) / (
                groups.cumcount() + self.strength
            )
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(X)
        result = X.copy()
        for key, mapping in self.maps_.items():
            result[key] = X[key].map(mapping).astype(float).fillna(self.prior)
        return result
