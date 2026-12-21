from typing import Self

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from ..core.base import Component, ContractError, require
from ..core.data import ordered


class Volatility(Component):
    """Zero mean GJR-GARCH(1,1,1). Decimal period returns, rescaled internally."""

    def fit(self, returns: pd.Series) -> Self:
        self._reset()
        ordered(returns)
        if len(returns) < 30 or returns.std() == 0:
            raise ContractError("Need at least 30 nonconstant returns")
        self.result_ = (
            require("arch", "finance")
            .arch_model(returns * 100, mean="Zero", vol="GARCH", p=1, o=1, q=1, rescale=False)
            .fit(disp="off")
        )
        if self.result_.convergence_flag:
            raise ContractError("GJR-GARCH did not converge")
        self.ready_ = True
        return self

    def forecast(self, horizon: int = 1) -> pd.Series:
        self._check()
        if horizon < 1:
            raise ContractError("Positive horizon required")
        return np.sqrt(self.result_.forecast(horizon=horizon).variance.iloc[-1]) / 100

    def filtered_var(self, confidence: float = 0.99) -> float:
        """One-step loss quantile using empirical standardized innovations."""
        if not 0 < confidence < 1:
            raise ContractError("Invalid confidence")
        return float(self.forecast().iloc[0] * np.quantile(-self.result_.std_resid, confidence))


def tail_risk(
    returns: pd.Series, threshold: float = 0.9, confidence: float = 0.99
) -> dict[str, float]:
    """Generalized Pareto fit above an empirical loss quantile."""
    ordered(returns)
    if not 0 < threshold < confidence < 1:
        raise ContractError("Require threshold below confidence")
    losses = -returns.to_numpy()
    u = np.quantile(losses, threshold)
    excess = losses[losses > u] - u
    if len(excess) < 20 or np.ptp(excess) == 0:
        raise ContractError("Need at least 20 nonconstant exceedances")
    shape, _, scale = genpareto.fit(excess, floc=0)
    mass = len(excess) / len(returns)
    if mass <= 1 - confidence:
        raise ContractError("Insufficient observed tail mass")
    var = u + genpareto.isf((1 - confidence) / mass, shape, scale=scale)
    es = (var + scale - shape * u) / (1 - shape) if shape < 1 else np.inf
    return dict(var=float(var), expected_shortfall=float(es), shape=float(shape))
