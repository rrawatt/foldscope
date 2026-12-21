from _data import sample

from foldscope.features import Selector

X, y, _ = sample()
selector = Selector(k=2).fit(X[:400], y[:400])
print(selector.importance_)
print(selector.transform(X[400:]).head())
