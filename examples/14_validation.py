from _data import sample

from foldscope import Model
from foldscope.validation import adversarial, validate
from foldscope.validation.statistics import delong

X, _, y = sample()
first = Model().fit(X[:300], y[:300])
second = Model().fit(X[["a"]][:300], y[:300])
evaluation = X[300:]
print(validate(first, X[:300], evaluation, y[300:]).to_frame())
print(adversarial(first, evaluation, y[300:], {"a": 0.2}).mean())
print(
    delong(
        y[300:],
        first.predict_proba(evaluation)[:, 1],
        second.predict_proba(evaluation[["a"]])[:, 1],
    )
)
