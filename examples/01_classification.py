import json
from pathlib import Path

from _data import sample

from foldscope import MLPipeline, default_registry
from foldscope.evaluation import classification

X, _, labels = sample()
config = Path(__file__).resolve().parents[1] / "configs/classification.json"
model = MLPipeline.from_config(json.loads(config.read_text()), default_registry())
model.fit(X[:400], labels[:400])
print(classification(labels[400:], model.predict(X[400:]), model.predict_proba(X[400:])))
