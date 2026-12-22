import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from foldscope import ContractError
from foldscope.evaluation import classification
from foldscope.models.precision import check_xgb_features
from foldscope.uncertainty import Calibration


def test_float32_roundoff_log_loss_is_finite_and_warning_free():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
    before = p.copy()
    truth = [0, 1, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        metrics = classification(truth, truth, p)
    expected = p.astype(np.float64)
    expected /= expected.sum(1, keepdims=True)
    assert metrics["log_loss"] == pytest.approx(
        -np.mean(np.log(expected[np.arange(3), truth])), abs=1e-14
    )
    np.testing.assert_array_equal(p, before)


@pytest.mark.parametrize(
    "row", [[0.0, 0.0], [0.8, 0.19], [0.500002, 0.5], [-0.001, 1.001], [np.nan, 0.2], [np.inf, 0.0]]
)
def test_probability_validation_before_normalisation(row):
    with pytest.raises(ContractError, match="Invalid class probabilities"):
        classification([0, 1], [0, 1], [row, [0.1, 0.9]])


@pytest.mark.parametrize("method", ["platt", "isotonic", "temperature"])
def test_float32_calibration_endpoints(method):
    X = pd.DataFrame({"x": [0, 1, 2, 3]})
    model = SimpleNamespace(
        task="classification",
        classes_=np.arange(2),
        training_index_=pd.Index([]),
        predict_proba=lambda X: np.array(
            [[1.0, 0.0], [0.9, 0.1], [0.2, 0.8], [0.0, 1.0]], dtype="float32"
        ),
    )
    with np.errstate(all="raise"):
        calibrated = Calibration(method).calibrate(model, X, [0, 0, 1, 1])
        result = calibrated.predict_proba(X)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result.sum(1), 1)


def test_float32_feature_collisions_and_range():
    X = pd.DataFrame({"amount": [1e6, 1e6 + 0.01, np.nan], "normal": [1.0, 2.0, 3.0]})
    before = X.copy()
    with pytest.warns(UserWarning, match="amount.*2 to 1") as caught:
        check_xgb_features(X, training=True)
    assert "normal" not in str(caught[0].message)
    pd.testing.assert_frame_equal(X, before)
    with pytest.raises(ContractError, match="float32 range"):
        check_xgb_features(X.assign(amount=1e40), training=False)
