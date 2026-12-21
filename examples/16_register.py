"""Register a task-specific specialization using only V1 algorithms."""

from _data import sample

from foldscope import Capability, MLPipeline, Model, default_registry


class CreditLogit(Model):
    def __init__(self, seed: int = 42):
        super().__init__("logistic", seed=seed, class_weight="balanced")


registry = default_registry()
registry.register(Capability("credit_logit", ("classification",), probabilities=True), CreditLogit)
X, _, y = sample()
model = MLPipeline([("credit", registry.create("credit_logit"))]).fit(X[:400], y[:400])
print(model.predict_proba(X[400:403]))
