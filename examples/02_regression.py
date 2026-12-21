from _data import sample

from foldscope import Model
from foldscope.evaluation import regression

X, y, _ = sample()
model = Model("ridge", "regression", options={"alpha": 1.0}).fit(X[:400], y[:400])
print(regression(y[400:], model.predict(X[400:])))
