"""Requires timeseries. Each fit only receives the prefix before its forecast origin."""

from _data import returns

from foldscope.evaluation import forecast
from foldscope.timeseries import Forecast

data = returns()
history = data.iloc[:-5]
model = Forecast("lightgbm", column="asset", periods=(1, 2, 5, 10), options={"n_estimators": 20})
pred = model.fit(history).forecast(5)
print(pred)
print(forecast(data.asset.iloc[-5:], pred, history.asset))
