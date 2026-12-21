from _data import sample

from foldscope.preprocessing.forest import MissForest
from foldscope.preprocessing.numeric import MedianImputer

X, _, _ = sample()
X.loc[::9, "a"] = float("nan")
for imputer in (MedianImputer(), MissForest(trees=10, iterations=2)):
    print(imputer.fit(X[:400]).transform(X[400:]).head())
