from _data import sample

from foldscope import Model
from foldscope.explainability import ale, permutation

X, y, _ = sample()
model = Model("ols", "regression").fit(X[:400], y[:400])
print(permutation(model, X[400:], y[400:]).values)
print(ale(model, X[400:], "a").values)
