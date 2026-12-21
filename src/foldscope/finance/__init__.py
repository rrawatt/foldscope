from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from ..core.base import ContractError
from ..core.config import Budget
from ..core.data import frame, ordered


def covariance(returns: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    ordered(returns)
    frame(returns, numeric=True)
    if periods < 1 or len(returns) < 2:
        raise ContractError("Need positive periods and multiple observations")
    cov = LedoitWolf().fit(returns).covariance_ * periods
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def portfolio(returns: pd.DataFrame, max_vol: float, periods: int = 252) -> pd.Series:
    """Maximize historical arithmetic return subject to a volatility ceiling and long-only simplex."""
    cov = covariance(returns, periods).to_numpy()
    if max_vol <= 0:
        raise ContractError("Positive volatility cap required")
    mu = returns.mean().to_numpy() * periods
    n = len(mu)

    def slack(w: Any) -> float:
        return float(max_vol**2 - w @ cov @ w)

    result = minimize(
        lambda w: -mu @ w,
        np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1),
            dict(type="ineq", fun=slack),
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success or slack(result.x) < -1e-9:
        raise ContractError(f"Portfolio optimization failed: {result.message}")
    return pd.Series(result.x, index=returns.columns, name="weight")


def european(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    years: float,
    paths: int = 100000,
    put: bool = False,
    budget: Budget = Budget(),
) -> dict[str, float]:
    """European option under risk-neutral GBM without dividends. Annual continuous rate."""
    if min(spot, strike, years) <= 0 or vol < 0 or paths < 2:
        raise ContractError("Check pricing inputs")
    budget.check_bytes(paths * 40)
    shocks = np.random.default_rng(budget.seed).normal(size=paths)
    terminal = spot * np.exp((rate - 0.5 * vol**2) * years + vol * np.sqrt(years) * shocks)
    pv = np.maximum((strike - terminal) if put else (terminal - strike), 0) * np.exp(-rate * years)
    return dict(price=float(pv.mean()), standard_error=float(pv.std(ddof=1) / np.sqrt(paths)))
