import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(160, 4)), columns=list("abcd"), index=np.arange(100, 260))
    y = 2 * X.a - X.b + 0.05 * rng.normal(size=len(X))
    return X, y, (y > 0).astype(int)
