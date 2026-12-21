from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .base import ContractError


def frame(X: pd.DataFrame, *, numeric: bool = False, missing: bool = False) -> pd.DataFrame:
    if (
        not isinstance(X, pd.DataFrame)
        or X.empty
        or not X.index.is_unique
        or not X.columns.is_unique
        or not all(isinstance(k, str) for k in X)
    ):
        raise ContractError(
            "Expected nonempty DataFrame with unique row IDs and unique string columns"
        )
    numbers = X.select_dtypes(include=["number", "bool"])
    if numeric and len(numbers.columns) != len(X.columns):
        raise ContractError("Numeric features required")
    if np.isinf(numbers.to_numpy(dtype=float, na_value=np.nan)).any() or (
        not missing and X.isna().any().any()
    ):
        raise ContractError("Infinite or unsupported missing value")
    return X


def target(X: pd.DataFrame, y: Any) -> np.ndarray:
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ContractError("Target index must match observations in order")
    a = np.asarray(y)
    if (
        a.shape != (len(X),)
        or pd.isna(a).any()
        or (a.dtype.kind in "fci" and not np.isfinite(a).all())
    ):
        raise ContractError("Expected one valid target per observation")
    return a


@dataclass(frozen=True)
class Schema:
    names: tuple[str, ...]
    kinds: tuple[str, ...]

    @classmethod
    def infer(cls, X: pd.DataFrame) -> Schema:
        frame(X, missing=True)
        return cls(
            tuple(X.columns),
            tuple("numeric" if pd.api.types.is_numeric_dtype(d) else str(d) for d in X.dtypes),
        )

    def validate(self, X: pd.DataFrame) -> None:
        observed = self.infer(X)
        if observed != self:
            raise ContractError(f"Expected {self}, received {observed}")


def ordered(x: pd.Series | pd.DataFrame) -> None:
    if (
        x.empty
        or not x.index.is_unique
        or not x.index.is_monotonic_increasing
        or not np.isfinite(x.to_numpy(dtype=float)).all()
    ):
        raise ContractError("Need strictly increasing indexed finite observations")


def audit(X: pd.DataFrame, bounds: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """Identify every duplicated row and invalid numeric cell without dropping data."""
    invalid = X.isna() & False
    for k in X.select_dtypes("number"):
        invalid[k] = np.isinf(X[k]).fillna(False)
    for k, (low, high) in (bounds or {}).items():
        invalid[k] |= X[k].notna() & ~X[k].between(low, high)
    return dict(
        types=X.dtypes.astype(str),
        duplicates=X.duplicated(keep=False),
        missing=X.isna().mean(),
        invalid=invalid,
    )
