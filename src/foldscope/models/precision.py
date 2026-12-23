"""Detect float32 representation loss before XGBoost builds the training matrix."""

import warnings

import numpy as np
import pandas as pd

from ..core.base import ContractError
from ..core.policy import PrecisionWarning


def check_xgb_features(X: pd.DataFrame, *, training: bool) -> None:
    """Check finite range on every call, and distinct-value loss on training rows."""
    collisions = []
    for name, column in X.items():
        if column.dtype == np.float32 or pd.api.types.is_bool_dtype(column):
            continue
        with np.errstate(over="ignore"):
            values = column.to_numpy(dtype=np.float32, na_value=np.nan)
        if np.isinf(values).any():
            raise ContractError(
                f"Feature {name!r} exceeds the float32 range used by XGBoost. "
                "Rescale it before fitting and use the same transformation at inference."
            )
        if training:
            original = column.nunique()
            reduced = pd.Series(values).nunique()
            if reduced < original:
                collisions.append(f"{name!r} ({original} to {reduced} unique values)")
    if collisions:
        warnings.warn(
            "XGBoost float32 conversion merges distinct training values in "
            + ", ".join(collisions)
            + ". Consider centering these features in higher precision before fitting.",
            PrecisionWarning,
            stacklevel=3,
        )
