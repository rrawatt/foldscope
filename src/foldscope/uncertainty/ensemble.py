from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from ..core.base import Component, ContractError
from ..core.data import Schema, frame, target


class DeepEnsemble(Component):
    """Between-network disagreement for a scalar regression target."""

    def __init__(self, members: int = 5, seed: int = 42, batch_size: int = 32, epochs: int = 300):
        self.members = members
        self.seed = seed
        self.batch_size = batch_size
        self.epochs = epochs

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True))
        if self.members < 2:
            raise ContractError("Need multiple networks")
        labels = target(X, y)
        self.models_ = [
            MLPRegressor(
                hidden_layer_sizes=(32, 16),
                random_state=self.seed + i,
                max_iter=self.epochs,
                batch_size=min(len(X), self.batch_size),
            ).fit(X, labels)
            for i in range(self.members)
        ]
        self.ready_ = True
        return self

    def posterior(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(frame(X))
        preds = np.stack([model.predict(X) for model in self.models_])
        return pd.DataFrame(dict(mean=preds.mean(0), std=preds.std(0, ddof=1)), index=X.index)
