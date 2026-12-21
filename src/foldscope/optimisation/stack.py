from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import Component, ContractError
from ..core.data import target
from ..models import Model
from .splits import folds


class Stacking(Component):
    """IID, binary or continuous targets. Supply complete pipelines as base models."""

    def __init__(self, bases: list[Any], task: str = "regression", cv: int = 5, seed: int = 42):
        self.bases = bases
        self.task = task
        self.cv = cv
        self.seed = seed

    def _output(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(X)[:, 1] if self.task == "classification" else model.predict(X)

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        labels = target(X, y)
        binary = self.task == "classification"
        if (
            not self.bases
            or any(m.task != self.task for m in self.bases)
            or (binary and len(np.unique(labels)) != 2)
            or not isinstance(self.cv, int)
        ):
            raise ContractError("Check stacking tasks and IID fold count")
        splits = folds(X, y, self.task, self.cv, self.seed)
        oof = np.empty((len(X), len(self.bases)))
        self.models_ = []
        for j, base in enumerate(self.bases):
            for a, b in splits:
                fit = clone(base).fit(X.iloc[a], labels[a])
                oof[b, j] = self._output(fit, X.iloc[b])
            self.models_.append(clone(base).fit(X, labels))
        self.meta_ = Model("logistic" if binary else "ols", self.task).fit(
            pd.DataFrame(oof, index=X.index, columns=[str(i) for i in range(len(self.bases))]),
            labels,
        )
        if binary:
            self.classes_ = self.meta_.classes_
        self.training_index_ = X.index.copy()
        self.ready_ = True
        return self

    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        return pd.DataFrame(
            {str(i): self._output(m, X) for i, m in enumerate(self.models_)},
            index=X.index,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        features = self._features(X)
        return self.meta_.predict(features)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        features = self._features(X)
        return self.meta_.predict_proba(features)

    def score(self, X: pd.DataFrame, y: Any) -> float:
        features = self._features(X)
        return self.meta_.score(features, y)
