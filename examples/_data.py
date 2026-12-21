"""Small deterministic synthetic datasets shared by the examples."""

import numpy as np
import pandas as pd


def sample() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(500, 5)), columns=list("abcde"))
    y = X.a - 0.7 * X.b + 0.25 * rng.normal(size=len(X))
    return X, y, (y > 0).astype(int)


def returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-01", periods=750)
    return pd.DataFrame(0.01 * rng.normal(size=(750, 2)), columns=["asset", "market"], index=idx)
