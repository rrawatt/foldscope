"""Supervised selection and unsupervised projections."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.neural_network import MLPRegressor

from ..core.base import ContractError, Transform, require
from ..core.data import Schema, frame, target


class Selector(Transform):
    def __init__(
        self,
        method: str = "elastic_net",
        task: str = "regression",
        k: int | None = None,
        alpha: float = 0.01,
        l1_ratio: float = 0.5,
        seed: int = 42,
    ):
        self.method = method
        self.task = task
        self.k = k
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True))
        labels = target(X, y)
        classification = self.task == "classification"
        if self.task not in {"classification", "regression"} or self.alpha <= 0:
            raise ContractError("Unknown task or nonpositive penalty")
        if self.method == "elastic_net":
            model = (
                LogisticRegression(
                    solver="saga",
                    C=1 / self.alpha,
                    l1_ratio=self.l1_ratio,
                    random_state=self.seed,
                    max_iter=3000,
                )
                if classification
                else ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=3000)
            )
            self.backend_ = model.fit(X, labels)
            scores = np.linalg.norm(np.atleast_2d(model.coef_), axis=0)
        elif self.method == "mutual_info":
            fn = mutual_info_classif if classification else mutual_info_regression
            scores = fn(X, labels, random_state=self.seed)
        elif self.method == "boruta":
            base = (RandomForestClassifier if classification else RandomForestRegressor)(
                max_depth=5, random_state=self.seed
            )
            self.backend_ = (
                require("boruta", "features")
                .BorutaPy(base, n_estimators="auto", random_state=self.seed)
                .fit(X.to_numpy(), labels)
            )
            scores = self.backend_.support_.astype(float)
        else:
            raise ContractError(self.method)
        self.importance_ = pd.Series(scores, index=X.columns)
        if self.k is not None and not 1 <= self.k <= X.shape[1]:
            raise ContractError("Invalid feature count")
        chosen = (
            self.importance_.nlargest(self.k).index
            if self.k
            else self.importance_[self.importance_ > 0].index
        )
        self.output_columns_ = X.columns[X.columns.isin(chosen)]
        if not len(self.output_columns_):
            raise ContractError("No features selected. Adjust regularization or specify k.")
        self.ready_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(frame(X))
        return X.loc[:, self.output_columns_].copy()


class Projection(Transform):
    """PCA, UMAP or an undercomplete ReLU autoencoder."""

    def __init__(
        self,
        method: str = "pca",
        dimensions: int = 2,
        seed: int = 42,
        epochs: int = 300,
        batch_size: int = 32,
        quantile: float = 0.99,
    ):
        self.method = method
        self.dimensions = dimensions
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.quantile = quantile

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True))
        if self.dimensions < 1:
            raise ContractError("Positive dimensions required")
        if self.method == "pca":
            self.backend_ = PCA(n_components=self.dimensions, random_state=self.seed).fit(X)
            self.explained_variance_ratio_ = self.backend_.explained_variance_ratio_
        elif self.method == "umap":
            self.backend_ = (
                require("umap", "features")
                .UMAP(
                    n_components=self.dimensions,
                    random_state=self.seed,
                    compatibility_layout=True,
                    n_jobs=1,
                )
                .fit(X)
            )
        elif self.method == "autoencoder":
            if self.dimensions >= X.shape[1] or not 0 < self.quantile < 1:
                raise ContractError("Need a bottleneck and an interior quantile")
            self.backend_ = MLPRegressor(
                hidden_layer_sizes=(self.dimensions,),
                batch_size=min(self.batch_size, len(X)),
                max_iter=self.epochs,
                random_state=self.seed,
            ).fit(X, X.to_numpy())
            self.cutoff_ = np.quantile(self._error(X), self.quantile)
        else:
            raise ContractError(self.method)
        self.output_columns_ = pd.Index([f"{self.method}_{i}" for i in range(self.dimensions)])
        self.ready_ = True
        return self

    def _error(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean((X.to_numpy() - self.backend_.predict(X)) ** 2, axis=1)

    def detect(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        if self.method != "autoencoder":
            raise ContractError("Select the autoencoder")
        self.schema_.validate(frame(X))
        scores = self._error(X)
        return pd.DataFrame(dict(score=scores, flag=scores > self.cutoff_), index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(frame(X))
        model = self.backend_
        values = (
            np.maximum(0, X.to_numpy() @ model.coefs_[0] + model.intercepts_[0])
            if self.method == "autoencoder"
            else model.transform(X)
        )
        return pd.DataFrame(values, index=X.index, columns=self.output_columns_)
