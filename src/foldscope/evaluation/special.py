from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ..core.base import ContractError, require
from ..core.data import frame
from ..monitoring import vector
from . import paired, ratio


def risk(
    returns: Any,
    confidence: float = 0.99,
    periods: int = 252,
    risk_free: float = 0.0,
    var: Any = None,
) -> dict[str, float]:
    r = vector(returns)
    if min(r) < -1 or len(r) < 2 or not 0 < confidence < 1 or periods <= 0:
        raise ContractError("Check simple returns, level and annualization")
    loss = -r
    q = np.quantile(loss, confidence)
    cutoff = q if var is None else (float(var) if np.ndim(var) == 0 else paired(loss, var)[1])
    wealth = np.r_[1.0, np.cumprod(1 + r)]
    excess = r - risk_free
    return dict(
        var=q,
        exceedance_frequency=np.mean(loss > cutoff),
        expected_shortfall=q + np.maximum(loss - q, 0).mean() / (1 - confidence),
        max_drawdown=np.max(1 - wealth / np.maximum.accumulate(wealth)),
        sharpe=ratio(excess.mean(), excess.std(ddof=1)) * np.sqrt(periods),
        sortino=ratio(excess.mean(), np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
        * np.sqrt(periods),
    )


def survival(time: Any, event: Any, hazard: Any) -> float:
    t, e = paired(time, event)
    _, h = paired(t, hazard)
    if min(t) <= 0 or not np.isin(e, [0, 1]).all():
        raise ContractError("Invalid time/event")
    try:
        return float(require("lifelines.utils", "survival").concordance_index(t, -h, e))
    except ZeroDivisionError:
        return float("nan")


def causal(truth: Any, estimate: Any) -> dict[str, float]:
    t, e = paired(truth, estimate)
    return dict(ate_error=float(e.mean() - t.mean()), pehe=float(np.sqrt(np.mean((e - t) ** 2))))


def synthetic(real: pd.DataFrame, generated: pd.DataFrame) -> pd.Series:
    if not frame(real, numeric=True).columns.equals(frame(generated, numeric=True).columns):
        raise ContractError("Schema mismatch")
    return pd.Series(
        {k: wasserstein_distance(real[k], generated[k]) for k in real},
        name="marginal_wasserstein",
    )


def recommendation(relevant: set[Any], ranked: list[Any], k: int = 10) -> dict[str, float]:
    if k < 1 or len(set(ranked)) != len(ranked) or not relevant:
        raise ContractError("Require positives and distinct recommendations")
    hit = np.array([item in relevant for item in ranked[:k]])
    weights = 1 / np.log2(2 + np.arange(k))
    return dict(
        precision=hit.sum() / k,
        recall=hit.sum() / len(relevant),
        ndcg=float(hit @ weights[: len(hit)] / weights[: min(k, len(relevant))].sum()),
    )
