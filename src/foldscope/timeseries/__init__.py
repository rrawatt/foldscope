"""Forecasts indexed by lead time in observation intervals."""

from typing import Any, Self

import numpy as np
import pandas as pd

from ..checkpoints import Checkpoints
from ..core.base import Component, ContractError, require
from ..core.data import frame, ordered
from ..core.policy import controls, experimental
from ..core.resources import execution, preflight
from ..models import Model


def lags(
    X: pd.DataFrame, periods: tuple[int, ...] = (1, 2, 5), window: int | None = None
) -> pd.DataFrame:
    """Features for t with most recent information at t-1."""
    ordered(X)
    frame(X, numeric=True)
    if not periods or min(periods) < 1 or len(set(periods)) != len(periods):
        raise ContractError("Unique positive lags required")
    parts = [X.shift(i).add_suffix(f"_lag{i}") for i in periods]
    if window is not None:
        if window < 1:
            raise ContractError("Window must be positive")
        parts.append(X.shift(1).rolling(window).mean().add_suffix("_mean"))
    return pd.concat(parts, axis=1)


class Forecast(Component):
    """AutoARIMA, direct multi-horizon LightGBM or zero-shot Chronos-Bolt."""

    def __init__(
        self,
        method: str = "autoarima",
        column: str | None = None,
        periods: tuple[int, ...] = (1, 2, 5),
        options: dict[str, Any] | None = None,
        seed: int = 42,
        device: str = "cpu",
        checkpoint: str | None = None,
    ):
        self.method = method
        self.column = column
        self.periods = periods
        self.options = options
        self.seed = seed
        self.device = device
        self.checkpoint = checkpoint

    def fit(self, history: pd.Series | pd.DataFrame) -> Self:
        self._reset()
        ordered(history)
        if self.device != "cpu" and self.method != "chronos":
            raise ContractError("Only Chronos supports device selection in Forecast")
        if self.method == "lightgbm":
            if not isinstance(history, pd.DataFrame) or self.column not in history:
                raise ContractError("Specify target column in a history frame")
            self.design_ = lags(history, self.periods).dropna()
            if self.design_.empty:
                raise ContractError("Insufficient observations to build lags")
            self.future_ = pd.concat(
                [
                    history.iloc[[-i]].reset_index(drop=True).add_suffix(f"_lag{i}")
                    for i in self.periods
                ],
                axis=1,
            )
        elif not isinstance(history, pd.Series):
            raise ContractError("Univariate Series required")
        elif self.method == "autoarima":
            self.backend_ = require("pmdarima", "timeseries").auto_arima(
                history.to_numpy(), **(self.options or {})
            )
        elif self.method == "chronos":
            with controls():
                experimental("chronos")
                cache = Checkpoints()
                backend = require("chronos", "chronos")
                path = cache.verify("chronos", self.checkpoint)
                self.checkpoint_ = {**cache.describe("chronos"), "path": str(path)}
                self.resources_ = preflight(
                    history.nbytes, checkpoint_bytes=self.checkpoint_["bytes"], device=self.device
                )
                with execution(self.resources_):
                    self.backend_ = backend.BaseChronosPipeline.from_pretrained(
                        str(path), device_map=self.resources_["device"], local_files_only=True
                    )
        else:
            raise ContractError(self.method)
        self.history_ = history.copy()
        self.ready_ = True
        return self

    def forecast(self, horizon: int) -> pd.Series:
        self._check()
        if horizon < 1:
            raise ContractError("Positive horizon required")
        if self.method == "lightgbm":
            if len(self.design_) <= horizon:
                raise ContractError("Insufficient training history")
            values = []
            for h in range(horizon):
                labels = self.history_[self.column].shift(-h).reindex(self.design_.index).dropna()
                model = Model("lightgbm", "regression", self.options, seed=self.seed).fit(
                    self.design_.loc[labels.index], labels
                )
                values.append(model.predict(self.future_)[0])
        elif self.method == "autoarima":
            values = self.backend_.predict(n_periods=horizon)
        else:
            torch = require("torch", "chronos")
            inputs = torch.tensor(self.history_.to_numpy(), dtype=torch.float32)
            with execution(self.resources_):
                _, means = self.backend_.predict_quantiles(inputs, prediction_length=horizon)
            values = means.reshape(-1).cpu().numpy()
        return pd.Series(
            np.asarray(values),
            index=pd.RangeIndex(1, horizon + 1, name="lead"),
            name="forecast",
        )
