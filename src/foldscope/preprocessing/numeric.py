from typing import Any, Self

import pandas as pd
from sklearn.preprocessing import PowerTransformer, RobustScaler

from ..core.base import ContractError, Transform
from ..core.data import Schema, frame


class MedianImputer(Transform):
    def __init__(self, indicators: bool = True):
        self.indicators = indicators

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True, missing=True))
        self.medians_ = X.astype(float).median()
        if self.medians_.isna().any():
            raise ContractError("Entirely missing column")
        self.output_columns_ = (
            X.columns.append(X.columns + "__missing") if self.indicators else X.columns
        )
        if not self.output_columns_.is_unique:
            raise ContractError("Indicator name collision")
        self.ready_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(X)
        filled = X.astype(float).fillna(self.medians_)
        return (
            pd.concat([filled, X.isna().astype(int).add_suffix("__missing")], axis=1)
            if self.indicators
            else filled
        )


class NumericTransform(Transform):
    def __init__(self, method: str = "robust"):
        self.method = method

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True))
        if self.method not in ("robust", "yeo_johnson"):
            raise ContractError(self.method)
        self.backend_ = (
            RobustScaler() if self.method == "robust" else PowerTransformer(method="yeo-johnson")
        ).fit(X)
        self.output_columns_ = X.columns
        self.ready_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(frame(X))
        return pd.DataFrame(self.backend_.transform(X), index=X.index, columns=self.output_columns_)


class ChainedImputer(Transform):
    """Numeric chained equations. For MICE use transform_multiple for separate draws."""

    def __init__(self, draws: int = 5, iterations: int = 10, seed: int = 42):
        self.draws = draws
        self.iterations = iterations
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        self._reset()
        self.schema_ = Schema.infer(frame(X, numeric=True, missing=True))
        if X.isna().all().any() or X.shape[1] < 2 or min(self.draws, self.iterations) < 1:
            raise ContractError("Need two observed features and positive draws/iterations")
        self.output_columns_ = X.columns
        self.models_ = []
        for i in range(self.draws):
            self.models_.append(
                IterativeImputer(
                    random_state=self.seed + i,
                    max_iter=self.iterations,
                    sample_posterior=True,
                ).fit(X)
            )
        self.ready_ = True
        return self

    def transform_multiple(self, X: pd.DataFrame) -> list[pd.DataFrame]:
        from copy import deepcopy

        self._check()
        self.schema_.validate(X)
        return [
            pd.DataFrame(
                deepcopy(m).transform(X),
                index=X.index,
                columns=X.columns,
            )
            for m in self.models_
        ]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return sum(self.transform_multiple(X)) / len(self.models_)
