"""Inductive MissForest. Store accepted sweeps and replay without refitting."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ..core.base import ContractError, Transform
from ..core.data import Schema


class MissForest(Transform):
    """Non-numeric and Boolean features are categorical. Forest inputs use one-hot levels."""

    def __init__(self, trees: int = 100, iterations: int = 10, seed: int = 42):
        self.trees = trees
        self.iterations = iterations
        self.seed = seed

    def _initial(self, X: pd.DataFrame) -> pd.DataFrame:
        work = X.copy()
        for col in X:
            if col in self.categories_:
                values = X[col].astype(object)
                work[col] = values.where(values.notna(), self.initial_[col]).astype(object)
            else:
                work[col] = X[col].astype(float).fillna(self.initial_[col])
        return work

    def _design(self, work: pd.DataFrame, exclude: str) -> np.ndarray:
        pieces = []
        for k in work:
            if k == exclude:
                continue
            if k in self.categories_:
                pieces.append(work[k].to_numpy()[:, None] == self.categories_[k][None, :])
            else:
                pieces.append(work[k].to_numpy()[:, None])
        return np.hstack(pieces).astype(float)

    def _change(self, old: pd.DataFrame, new: pd.DataFrame, missing: pd.DataFrame) -> np.ndarray:
        change = []
        cats = list(self.categories_)
        numeric = [c for c in new if c not in cats]
        if numeric and missing[numeric].any().any():
            diff = np.sum((old[numeric].to_numpy() - new[numeric].to_numpy()) ** 2)
            change.append(diff / max(np.sum(new[numeric].to_numpy() ** 2), 1e-16))
        if cats and missing[cats].any().any():
            change.append(
                (old[cats] != new[cats]).to_numpy().sum() / missing[cats].to_numpy().sum()
            )
        return np.array(change or [0.0])

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._reset()
        self.schema_ = Schema.infer(X)
        if min(self.iterations, self.trees) < 1 or X.shape[1] < 2 or X.isna().all().any():
            raise ContractError("Need positive forest settings and >=2 observed columns")
        self.output_columns_ = X.columns
        self.categories_ = {
            k: X[k].dropna().unique().to_numpy()
            if isinstance(X[k].dtype, pd.CategoricalDtype)
            else np.asarray(X[k].dropna().unique())
            for k in X
            if not pd.api.types.is_numeric_dtype(X[k]) or pd.api.types.is_bool_dtype(X[k])
        }
        self.initial_ = {
            k: X[k].mode().iloc[0] if k in self.categories_ else X[k].mean() for k in X
        }
        missing = X.isna()
        work = self._initial(X)
        order = missing.sum().sort_values(kind="stable").index
        self.sweeps_: list[dict[str, Any]] = []
        previous = None
        for i in range(self.iterations):
            old = work.copy()
            sweep = {}
            for j, col in enumerate(order):
                mask = missing[col].to_numpy()
                design = self._design(work, col)
                cls = RandomForestClassifier if col in self.categories_ else RandomForestRegressor
                model = cls(n_estimators=self.trees, random_state=self.seed + i * len(order) + j)
                observed = work.loc[~mask, col].infer_objects().to_numpy()
                model.fit(design[~mask], observed)
                if mask.any():
                    work.loc[mask, col] = model.predict(design[mask])
                sweep[col] = model
            change = self._change(old, work, missing)
            if previous is not None and np.all(change >= previous):
                break
            self.sweeps_.append(sweep)
            if not change.any():
                break
            previous = change
        self.ready_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check()
        self.schema_.validate(X)
        work = self._initial(X)
        for sweep in self.sweeps_:
            for col, model in sweep.items():
                mask = X[col].isna()
                if mask.any():
                    work.loc[mask, col] = model.predict(self._design(work.loc[mask], col))
        return work
