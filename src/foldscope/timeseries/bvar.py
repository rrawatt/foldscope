from typing import Self

import numpy as np
import pandas as pd

from ..core.base import Component, ContractError
from ..core.data import frame, ordered
from . import lags


class BayesianVAR(Component):
    """Conjugate matrix-normal inverse-Wishart VAR with intercept. Forecasts integrate parameter uncertainty."""

    def __init__(
        self,
        order: int = 1,
        precision: float = 1.0,
        scale: float = 1.0,
        draws: int = 500,
        seed: int = 42,
    ):
        self.order = order
        self.precision = precision
        self.scale = scale
        self.draws = draws
        self.seed = seed

    def fit(self, history: pd.DataFrame) -> Self:
        self._reset()
        ordered(history)
        frame(history, numeric=True)
        if min(self.precision, self.scale, self.order, self.draws) <= 0 or self.order >= len(
            history
        ):
            raise ContractError("Invalid prior, order or draw count")
        design = lags(history, tuple(range(1, self.order + 1))).dropna().to_numpy()
        x = np.column_stack([np.ones(len(design)), design])
        y = history.iloc[self.order :].to_numpy(dtype=float)
        precision = x.T @ x + self.precision * np.eye(x.shape[1])
        self.mean_ = np.linalg.solve(precision, x.T @ y)
        self.row_cov_ = np.linalg.inv(precision)
        residual = y - x @ self.mean_
        self.scale_ = (
            self.scale * np.eye(y.shape[1])
            + residual.T @ residual
            + self.precision * self.mean_.T @ self.mean_
        )
        self.df_ = y.shape[1] + 2 + len(y)
        self.state_ = history.to_numpy(dtype=float)[::-1][: self.order].ravel()
        self.names_ = history.columns
        self.ready_ = True
        return self

    def forecast(self, horizon: int) -> pd.DataFrame:
        from scipy.stats import invwishart

        self._check()
        if horizon < 1:
            raise ContractError("Positive horizon required")
        rng = np.random.default_rng(self.seed)
        p = len(self.names_)
        total = np.zeros((horizon, p))
        root = np.linalg.cholesky(self.row_cov_)
        for _ in range(self.draws):
            cov = np.atleast_2d(invwishart.rvs(self.df_, self.scale_, random_state=rng))
            factor = np.linalg.cholesky(cov)
            coef = self.mean_ + root @ rng.normal(size=self.mean_.shape) @ factor.T
            state = self.state_.copy()
            for row in total:
                new = np.r_[1.0, state] @ coef + factor @ rng.normal(size=p)
                row += new
                state = np.r_[new, state[:-p]]
        return pd.DataFrame(
            total / self.draws,
            columns=self.names_,
            index=pd.RangeIndex(1, horizon + 1, name="lead"),
        )
