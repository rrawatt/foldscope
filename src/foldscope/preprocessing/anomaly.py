from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from ..core.base import ContractError, Transform, require
from ..core.data import Schema, frame, ordered


class Detector(Transform):
    """Flag, append score, or inspect separately. Never removes rows."""

    def __init__(
        self,
        method: str = "mad",
        threshold: float = 3.5,
        contamination: float | str = "auto",
        neighbors: int = 20,
        seed: int = 42,
        treatment: str = "flag",
    ):
        self.method = method
        self.threshold = threshold
        self.contamination = contamination
        self.neighbors = neighbors
        self.seed = seed
        self.treatment = treatment

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        frame(X, numeric=True)
        self.schema_ = Schema.infer(X)
        if self.treatment not in ("flag", "score", "inspect") or self.threshold <= 0:
            raise ContractError("Invalid treatment or MAD threshold")
        self.output_columns_ = (
            X.columns
            if self.treatment == "inspect"
            else X.columns.append(pd.Index(["anomaly_" + self.treatment]))
        )
        if not self.output_columns_.is_unique:
            raise ContractError("Anomaly column exists")
        if self.method == "mad":
            self.center_ = X.median()
            self.scale_ = (X - self.center_).abs().median() / 0.6744897501960817
        elif self.method == "isolation":
            self.backend_ = IsolationForest(
                contamination=self.contamination, random_state=self.seed
            ).fit(X)
        elif self.method == "lof":
            if not 1 <= self.neighbors < len(X):
                raise ContractError("Need more training rows than LOF neighbors")
            self.backend_ = LocalOutlierFactor(
                novelty=True,
                n_neighbors=self.neighbors,
                contamination=self.contamination,
            ).fit(X.to_numpy())
        else:
            raise ContractError(self.method)
        self.ready_ = True
        return self

    def detect(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(frame(X, numeric=True))
        if self.method == "mad":
            delta = (X - self.center_).abs()
            z = delta / self.scale_.replace(0, np.nan)
            # A point mass has no finite standardized distance away from its center.
            score = (
                z.fillna((delta > 0).astype(float) * (self.threshold + 1)).max(axis=1)
                - self.threshold
            )
        else:
            score = -self.backend_.decision_function(X.to_numpy() if self.method == "lof" else X)
        return pd.DataFrame({"score": score, "flag": score > 0}, index=X.index)

    def _append(self, X: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
        if self.treatment == "inspect":
            return X.copy()
        return X.assign(**{"anomaly_" + self.treatment: d[self.treatment].astype(float)})

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._append(X, self.detect(X))

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **params: Any) -> pd.DataFrame:
        self.fit(X, y)
        if self.method != "lof":
            return self.transform(X)
        score = self.backend_.offset_ - self.backend_.negative_outlier_factor_
        return self._append(X, pd.DataFrame({"score": score, "flag": score > 0}, index=X.index))


def stl_mad(series: pd.Series, period: int, threshold: float = 3.5) -> pd.DataFrame:
    """Retrospective only. STL smoothing is two-sided."""
    ordered(series)
    if period < 2 or len(series) < 2 * period:
        raise ContractError("Require two complete periods")
    residual = (
        require("statsmodels.tsa.seasonal", "timeseries")
        .STL(series, period=period, robust=True)
        .fit()
        .resid.to_frame("residual")
    )
    return Detector(threshold=threshold).fit(residual).detect(residual)
