"""Requires finance. Rolling one-step forecasts in decimal loss units."""

from _data import returns

from foldscope.finance.risk import Volatility
from foldscope.validation.statistics import var_backtest

r = returns().asset
limits = [Volatility().fit(r.iloc[i - 400 : i]).filtered_var(0.95) for i in range(650, 750)]
for result in var_backtest(-r.iloc[650:], limits, 0.95).values():
    print(result.record())
