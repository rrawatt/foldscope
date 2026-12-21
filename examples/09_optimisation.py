"""Requires optimisation."""

from _data import sample

from foldscope import Budget, Model
from foldscope.optimisation import Search

X, y, _ = sample()
search = Search(
    Model("ridge", "regression"),
    lambda t: {"options": {"alpha": t.suggest_float("alpha", 0.01, 10, log=True)}},
    cv=3,
    budget=Budget(trials=4),
)
search.fit(X[:400], y[:400])
print(search.best_params_, search.best_model_.score(X[400:], y[400:]))
