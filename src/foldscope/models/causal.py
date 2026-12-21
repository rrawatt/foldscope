"""Partially linear double machine learning with IID cross-fitting."""

from typing import Any

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from ..core.base import ContractError, require
from ..core.data import frame, target


def double_ml(
    X: pd.DataFrame,
    treatment: Any,
    outcome: Any,
    folds: int = 5,
    seed: int = 42,
    learner: Any = None,
) -> pd.DataFrame:
    """Constant slope, continuous treatment. A learner must satisfy sklearn regression contracts."""
    frame(X, numeric=True)
    if {"_d", "_y"} & set(X):
        raise ContractError("Reserved column")
    dml = require("doubleml", "causal")
    data = dml.DoubleMLData(
        X.assign(_d=target(X, treatment), _y=target(X, outcome)),
        y_col="_y",
        d_cols="_d",
    )
    nuisance = Ridge() if learner is None else learner
    plr = dml.DoubleMLPLR(data, nuisance, nuisance, n_folds=folds, draw_sample_splitting=False)
    plr.set_sample_splitting(list(KFold(folds, shuffle=True, random_state=seed).split(X)))
    return plr.fit().summary
