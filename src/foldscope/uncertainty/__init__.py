"""Holdout calibration and distribution-free regression intervals."""

from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ..core.base import Component, ContractError
from ..core.data import frame, target
from ..core.probability import probability_matrix


def check_holdout(model: Any, X: pd.DataFrame, task: str) -> None:
    frame(X, missing=True)
    if model.task != task or len(model.training_index_.intersection(X.index)):
        raise ContractError(f"Expected fitted {task} model and disjoint observation IDs")


class Calibration(Component):
    def __init__(self, method: str = "platt"):
        self.method = method

    def calibrate(self, model: Any, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        check_holdout(model, X, "classification")
        labels = target(X, y)
        if len(model.classes_) != 2 or not np.array_equal(model.classes_, np.unique(labels)):
            raise ContractError("Both binary classes required")
        z = (labels == model.classes_[1]).astype(int)
        p = probability_matrix(model.predict_proba(X), len(X), 2)[:, 1]
        scores = logit(p.clip(1e-10, 1 - 1e-10))
        if self.method == "platt":
            self.backend_ = LogisticRegression(C=1e6).fit(scores[:, None], z)
        elif self.method == "isotonic":
            self.backend_ = IsotonicRegression(out_of_bounds="clip").fit(p, z)
        elif self.method == "temperature":

            def nll(log_t: float) -> float:
                s = scores / np.exp(log_t)
                return float(-np.mean(log_expit((2 * z - 1) * s)))

            optimum = minimize_scalar(nll, bounds=(-6, 6), method="bounded")
            if not optimum.success:
                raise ContractError("Temperature optimization failed")
            self.temperature_ = np.exp(optimum.x)
        else:
            raise ContractError(self.method)
        self.model_ = model
        self.classes_ = model.classes_
        self.training_index_ = model.training_index_.union(X.index)
        self.ready_ = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        p = probability_matrix(self.model_.predict_proba(X), len(X), 2)[:, 1]
        s = logit(p.clip(1e-10, 1 - 1e-10))
        if self.method == "temperature":
            q = expit(s / self.temperature_)
        elif self.method == "platt":
            q = self.backend_.predict_proba(s[:, None])[:, 1]
        else:
            q = self.backend_.predict(p)
        return np.column_stack([1 - q, q])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    task = "classification"


class Conformal(Component):
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def calibrate(self, model: Any, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        check_holdout(model, X, "regression")
        if not 0 < self.alpha < 1:
            raise ContractError("Alpha outside (0,1)")
        self.scores_ = np.sort(np.abs(target(X, y) - model.predict(X)))
        self.training_index_ = model.training_index_.union(X.index)
        self.model_ = model
        self.ready_ = True
        return self

    def interval(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        k = int(np.ceil((len(self.scores_) + 1) * (1 - self.alpha)))
        q = self.scores_[k - 1] if k <= len(self.scores_) else np.inf
        pred = self.model_.predict(X)
        return pd.DataFrame(dict(lower=pred - q, upper=pred + q), index=X.index)


class AdaptiveConformal:
    """Sequential symmetric intervals. Call update exactly once after the outcome arrives."""

    def __init__(self, scores: Any, alpha: float = 0.1, gamma: float = 0.01, window: int = 250):
        s = np.asarray(scores, dtype=float)
        if (
            s.ndim != 1
            or not len(s)
            or not np.isfinite(s).all()
            or min(s) < 0
            or not 0 < alpha < 1
            or gamma <= 0
            or window < 1
        ):
            raise ContractError("Check initial absolute residuals and adaptation parameters")
        self.scores = list(s[-window:])
        self.alpha = self.level = alpha
        self.gamma = gamma
        self.window = window
        self.pending: tuple[float, float] | None = None

    def interval(self, prediction: float) -> tuple[float, float]:
        if self.pending is not None or not np.isfinite(prediction):
            raise ContractError("Need finite prediction and previous outcome")
        q = (
            np.inf
            if self.level <= 0
            else (
                -np.inf
                if self.level >= 1
                else float(np.quantile(self.scores, 1 - self.level, method="higher"))
            )
        )
        self.pending = prediction, q
        return prediction - q, prediction + q

    def update(self, actual: float) -> None:
        if self.pending is None or not np.isfinite(actual):
            raise ContractError("Issue interval first and supply finite outcome")
        prediction, q = self.pending
        score = abs(actual - prediction)
        self.level += self.gamma * (self.alpha - int(score > q))
        self.scores = (self.scores + [score])[-self.window :]
        self.pending = None
