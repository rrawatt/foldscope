from _data import sample

from foldscope import Model
from foldscope.evaluation import classification
from foldscope.uncertainty import Calibration

X, _, y = sample()
base = Model().fit(X[:300], y[:300])
cal = Calibration("platt").calibrate(base, X[300:400], y[300:400])
for model in (base, cal):
    test = X[400:]
    print(
        type(model).__name__,
        classification(y[400:], model.predict(test), model.predict_proba(test))["brier"],
    )
