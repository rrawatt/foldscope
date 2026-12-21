from _data import sample

from foldscope import Model
from foldscope.evaluation import intervals
from foldscope.uncertainty import Conformal

X, y, _ = sample()
base = Model("ols", "regression").fit(X[:300], y[:300])
cal = Conformal(0.1).calibrate(base, X[300:400], y[300:400])
band = cal.interval(X[400:])
print(intervals(y[400:], band.lower, band.upper, 0.1))
