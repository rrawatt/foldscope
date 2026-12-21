"""Time-series diagnostics. Regime decoding and segmentation are retrospective."""

import pandas as pd

from ..core.base import ContractError, require
from ..core.data import ordered


def kalman(
    series: pd.Series,
    process_var: float,
    measurement_var: float,
    initial: float = 0,
    variance: float = 1,
) -> pd.DataFrame:
    """Causal scalar random walk and additive independent Gaussian measurement errors."""
    ordered(series)
    if process_var < 0 or measurement_var <= 0 or variance < 0:
        raise ContractError("Invalid variance")
    rows = []
    for x in series:
        variance += process_var
        gain = variance / (variance + measurement_var)
        initial += gain * (x - initial)
        variance *= 1 - gain
        rows.append((initial, variance))
    return pd.DataFrame(rows, index=series.index, columns=["state", "variance"])


def regimes(X: pd.DataFrame, states: int = 2, seed: int = 42) -> pd.Series:
    ordered(X)
    model = require("hmmlearn.hmm", "timeseries").GaussianHMM(
        n_components=states, n_iter=100, random_state=seed
    )
    return pd.Series(model.fit(X.to_numpy()).predict(X.to_numpy()), index=X.index, name="regime")


def breaks(series: pd.Series, penalty: float) -> pd.Index:
    ordered(series)
    if penalty <= 0:
        raise ContractError("Positive penalty required")
    indices = (
        require("ruptures", "timeseries")
        .Pelt(model="l2", jump=1)
        .fit(series.to_numpy())
        .predict(pen=penalty)
    )
    return series.index.take(indices[:-1])
