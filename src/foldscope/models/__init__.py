from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils.class_weight import compute_sample_weight

from ..core.base import Component, ContractError, require
from ..core.config import Budget
from ..core.data import Schema, frame, target
from ..core.probability import probability_matrix
from .backends import build
from .precision import check_xgb_features


class Model(Component):
    """Single-output supervised model. Pass backend hyperparameters in options."""

    def __init__(
        self,
        algorithm: str = "logistic",
        task: str = "classification",
        options: dict[str, Any] | None = None,
        seed: int = 42,
        device: str = "cpu",
        class_weight: dict[Any, float] | str | None = None,
    ):
        self.algorithm = algorithm
        self.task = task
        self.options = options
        self.seed = seed
        self.device = device
        self.class_weight = class_weight

    def _data(self, X: pd.DataFrame) -> pd.DataFrame:
        return frame(
            X,
            numeric=self.algorithm != "catboost",
            missing=self.algorithm in {"catboost", "weighted_xgb", "lightgbm", "quantile"},
        )

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        schema = Schema.infer(self._data(X))
        labels = target(X, y)
        if self.task == "classification" and len(np.unique(labels)) < 2:
            raise ContractError("Need at least two classes")
        device = (
            Budget(device=self.device).resolve_device()
            if self.device == "auto" and self.algorithm in ("tabpfn", "tabicl", "catboost")
            else self.device
        )
        if self.algorithm == "tabpfn" and (
            len(X) > 10000
            or X.shape[1] > 500
            or (device == "cpu" and len(X) > 1000)
            or (self.task == "classification" and len(np.unique(labels)) > 10)
        ):
            raise ContractError("Outside wrapper TabPFN limits")
        options = dict(self.options or {})
        if self.algorithm == "weighted_xgb" and not np.array_equal(
            np.unique(labels), np.arange(len(np.unique(labels)))
        ):
            raise ContractError("Weighted XGBoost needs class labels 0 to K-1")
        if self.algorithm == "catboost":
            options.setdefault(
                "cat_features",
                list(X.select_dtypes(exclude=["number", "bool"]).columns),
            )
        weight = self.class_weight
        if self.algorithm == "weighted_xgb" and weight is None:
            weight = "balanced"
        kwargs = {}
        if weight is not None:
            if self.task != "classification" or self.algorithm in ("tabicl", "tabpfn"):
                raise ContractError("Weighting not supported")
            kwargs["sample_weight"] = compute_sample_weight(weight, labels)
        model = build(self.algorithm, self.task, self.seed, device, options)
        if self.algorithm == "weighted_xgb":
            check_xgb_features(X, training=True)
        model.fit(X, labels, **kwargs)
        self.backend_ = model
        self.schema_ = schema
        self.training_index_ = X.index.copy()
        if self.task == "classification":
            self.classes_ = np.asarray(model.classes_)
        self.ready_ = True
        return self

    def _validate(self, X: pd.DataFrame) -> None:
        self._check()
        self.schema_.validate(self._data(X))
        if self.algorithm == "weighted_xgb":
            check_xgb_features(X, training=False)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._validate(X)
        return np.asarray(self.backend_.predict(X)).reshape(len(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._validate(X)
        if self.task != "classification":
            raise ContractError("Classification required")
        raw = self.backend_.predict_proba(X)
        if self.algorithm == "weighted_xgb":
            return probability_matrix(raw, len(X), len(self.classes_))
        return np.asarray(raw)

    def score(self, X: pd.DataFrame, y: Any) -> float:
        metric = accuracy_score if self.task == "classification" else r2_score
        return float(metric(target(X, y), self.predict(X)))

    def interactions(self) -> pd.DataFrame:
        self._check()
        if self.algorithm != "catboost":
            raise ContractError("CatBoost required")
        names = self.schema_.names
        return pd.DataFrame(
            [
                (names[int(a)], names[int(b)], v)
                for a, b, v in self.backend_.get_feature_importance(type="Interaction")
            ],
            columns=["first", "second", "strength"],
        )

    def posterior(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        if self.algorithm != "gp":
            raise ContractError("Gaussian process required")
        mean, std = self.backend_.predict(X, return_std=True)
        return pd.DataFrame(dict(mean=mean, std=std), index=X.index)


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
