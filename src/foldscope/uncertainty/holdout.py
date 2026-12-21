"""Fold-local calibration for paired IID experiments."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from ..core.base import Component, ContractError
from ..core.data import target
from . import Calibration


class CalibratedClassifier(Component):
    """Wrap a complete pipeline so preprocessing is fitted after the internal split."""

    task = "classification"

    def __init__(
        self, estimator: Any, method: str = "platt", fraction: float = 0.25, seed: int = 42
    ):
        self.estimator = estimator
        self.method = method
        self.fraction = fraction
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        labels = target(X, y)
        if self.estimator.task != "classification" or not 0 < self.fraction < 1:
            raise ContractError("Check calibration task and fraction")
        a, b = train_test_split(
            np.arange(len(X)), test_size=self.fraction, stratify=labels, random_state=self.seed
        )
        base = clone(self.estimator).fit(X.iloc[a], labels[a])
        self.calibrator_ = Calibration(self.method).calibrate(base, X.iloc[b], labels[b])
        self.classes_ = base.classes_
        self.training_index_ = X.index.copy()
        self.ready_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.calibrator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.calibrator_.predict(X)

    def score(self, X: pd.DataFrame, y: Any) -> float:
        return float(accuracy_score(target(X, y), self.predict(X)))
