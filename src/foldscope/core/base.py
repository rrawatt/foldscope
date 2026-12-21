"""Estimator contracts and dependency boundaries."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any, Protocol, Self

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError


class ContractError(ValueError):
    """A schema, task, or statistical precondition was violated."""


class DependencyError(ImportError):
    """An optional backend or backend dependency is unavailable."""


def require(module: str, extra: str) -> Any:
    try:
        return importlib.import_module(module)
    except (ImportError, OSError) as exc:
        raise DependencyError(
            f"Cannot load {module}. Install foldscope[{extra}] and check native libraries. {exc}"
        ) from exc


class Predictor(Protocol):
    def fit(self, X: pd.DataFrame, y: Any) -> Self: ...
    def predict(self, X: pd.DataFrame) -> Any: ...


class Forecaster(Protocol):
    def fit(self, history: pd.Series) -> Self: ...
    def forecast(self, horizon: int) -> pd.Series: ...


class Component(BaseEstimator):
    """Invalidate learned attributes on parameter changes."""

    def set_params(self, **params: Any) -> Self:
        if params:
            self._reset()
        return super().set_params(**params)

    def _reset(self) -> None:
        for key in list(vars(self)):
            if key.endswith("_") and not key.startswith("_"):
                delattr(self, key)

    def _check(self) -> None:
        if not getattr(self, "ready_", False):
            raise NotFittedError(f"{type(self).__name__} needs fitting or calibration")


class Transform(TransformerMixin, Component, ABC):
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Any = None) -> Self: ...

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame: ...

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        self._check()
        return self.output_columns_.to_numpy()
