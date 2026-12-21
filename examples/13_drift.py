from _data import sample

from foldscope.monitoring import ks, shift

X, _, _ = sample()
current = X[400:] + 0.5
print(ks(X.a[:200], current.a).record())
print(shift(X[:200], current, permutations=99).record())
