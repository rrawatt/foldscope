from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

from ..core.base import Component, ContractError, require
from ..core.data import Schema, frame, target


class DensityClusters(Component):
    def __init__(self, min_cluster_size: int = 5):
        self.min_cluster_size = min_cluster_size

    def fit_predict(self, X: pd.DataFrame) -> pd.Series:
        self.backend_ = HDBSCAN(min_cluster_size=self.min_cluster_size, copy=True)
        return pd.Series(
            self.backend_.fit_predict(frame(X, numeric=True)),
            index=X.index,
            name="cluster",
        )


class CoxPH(Component):
    def __init__(self, penalizer: float = 0.0):
        self.penalizer = penalizer

    def fit(self, X: pd.DataFrame, duration: Any, event: Any) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True))
        t, e = target(X, duration), target(X, event)
        if np.any(t <= 0) or not np.isin(e, [0, 1]).all() or {"_time", "_event"} & set(X):
            raise ContractError("Check durations, binary events and reserved columns")
        self.backend_ = (
            require("lifelines", "survival")
            .CoxPHFitter(penalizer=self.penalizer)
            .fit(X.assign(_time=t, _event=e), "_time", "_event")
        )
        self.ready_ = True
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        self._check()
        self.schema_.validate(frame(X))
        return self.backend_.predict_partial_hazard(X)
