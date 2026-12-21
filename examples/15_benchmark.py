from _data import sample

from foldscope import Benchmark, MLPipeline, Model
from foldscope.preprocessing.numeric import MedianImputer

X, _, y = sample()
X.loc[::8, "a"] = float("nan")
base = MLPipeline([("fill", MedianImputer()), ("model", Model())])
variants = {"indicators": base, "plain": base.clone().set_params(fill__indicators=False)}
report = Benchmark(variants, cv=3, seeds=(7, 11)).run(X[:400], y[:400])
print(report.paired("indicators", "plain", "roc_auc"))
print(report.sensitivity("brier"))
