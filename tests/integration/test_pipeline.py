import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from foldscope import Benchmark, ContractError, MLPipeline, Model, default_registry
from foldscope.explainability import ale, permutation
from foldscope.features import Selector
from foldscope.optimisation.stack import Stacking
from foldscope.preprocessing.numeric import MedianImputer
from foldscope.uncertainty import AdaptiveConformal, Calibration, Conformal
from foldscope.validation import adversarial, scenarios, validate


def test_pipeline(data, tmp_path):
    X, _, z = data
    config = json.loads((Path(__file__).parents[2] / "configs/classification.json").read_text())
    p = MLPipeline.from_config(config, default_registry())
    p.set_params(model__options={"C": 2}).fit(X[:100], z[:100])
    assert p.score(X[100:], z[100:]) > 0.85
    assert p.fitted_steps_["fill"].medians_.equals(X.iloc[:100].median())
    with pytest.raises(NotFittedError):
        p.clone().predict(X)
    path = tmp_path / "model.joblib"
    p.save(path)
    np.testing.assert_array_equal(p.predict(X), p.load(path).predict(X))
    p.enable("scale", False)
    with pytest.raises(NotFittedError):
        p.predict(X)
    p.enable("scale").remove("fill").set_params(model=Model("majority")).fit(X, z)
    assert len(np.unique(p.predict(X))) == 1
    assert p.get_params()["model__algorithm"] == "majority"


def test_incompatible(data):
    X, y, z = data
    with pytest.raises(ContractError):
        MLPipeline([("bad", Model()), ("model", Model())]).fit(X, z)
    with pytest.raises(ContractError):
        MLPipeline([("bad", MedianImputer())]).fit(X, y)

    class Reorder(MedianImputer):
        def transform(self, X):
            return X.iloc[::-1]

    with pytest.raises(ContractError, match="alignment"):
        MLPipeline([("reverse", Reorder()), ("model", Model())]).fit(X, z)


@pytest.mark.parametrize("method", ["platt", "temperature", "isotonic"])
def test_calibration(method, data):
    X, _, z = data
    model = Model().fit(X[:80], z[:80])
    with pytest.raises(ContractError):
        Calibration(method).calibrate(model, X, z)
    cal = Calibration(method).calibrate(model, X[80:120], z[80:120])
    np.testing.assert_allclose(cal.predict_proba(X[120:]).sum(1), 1)
    report = validate(cal, X[:80], X[120:], z[120:])
    assert "brier" in report.to_json() and "covariate" in report.to_csv()


def test_intervals(data):
    X, y, _ = data
    model = Model("ols", "regression").fit(X[:80], y[:80])
    cal = Conformal(0.1).calibrate(model, X[80:120], y[80:120])
    result = cal.interval(X[120:])
    assert (result.upper - result.lower).iloc[0] == pytest.approx(2 * cal.scores_[36])
    aci = AdaptiveConformal(cal.scores_)
    aci.interval(1)
    with pytest.raises(ContractError):
        aci.interval(1)
    aci.update(5)
    assert aci.level < 0.1


def test_explain_stress(data):
    X, y, _ = data
    model = Model("ols", "regression").fit(X[:100], y[:100])
    assert permutation(model, X[100:], y[100:]).values["mean"].idxmax() == "a"
    effects = ale(model, X, "a").values
    assert np.average(effects.effect, weights=effects["count"]) == pytest.approx(0)
    assert len(scenarios(model, {"a": X, "b": X + 1}).rows) == 2
    stress = adversarial(model, X, y, {"a": 0.1})
    assert (stress.worst >= stress.baseline).all()


def test_benchmark(data):
    X, y, z = data
    p = MLPipeline([("selection", Selector(task="classification", k=2)), ("model", Model())])
    b = Benchmark({"p": p, "baseline": Model("majority")}, cv=3, seeds=(1, 2))
    report = b.run(X, z, groups=pd.Series(np.where(X.c > 0, "A", "B"), index=X.index))
    assert len(json.loads(report.to_json())) == 36
    assert report.paired("p", "baseline", "accuracy").difference.mean() > 0.25
    assert report.sensitivity("accuracy")["count"].eq(2).all()
    assert "fit_s" in report.to_csv()
    assert not hasattr(p, "ready_")
    with pytest.raises(ContractError):
        Benchmark({"p": p, "bad": Model("mean", "regression")})
    reg = Benchmark({"linear": Model("ols", "regression")}, cv=3).run(X, y)
    assert reg.to_frame().r2.min() > 0.9


def test_stack(data):
    X, _, z = data
    model = Stacking([Model(), Model("majority")], "classification").fit(X[:120], z[:120])
    assert model.score(X[120:], z[120:]) > 0.85


def test_fold_local_calibration(data):
    from foldscope.uncertainty.holdout import CalibratedClassifier

    X, _, z = data
    base = MLPipeline([("fill", MedianImputer()), ("model", Model())])
    cal = CalibratedClassifier(base)
    cal.fit(X, z)
    assert len(cal.calibrator_.model_.training_index_) == 120
    report = Benchmark({"first": cal, "second": CalibratedClassifier(base, "isotonic")}, cv=2).run(
        X, z
    )
    assert report.paired("first", "second", "brier").shape == (2, 3)


def test_feature_selection_is_refit_inside_training_folds(data):
    from foldscope.optimisation.splits import folds

    X, _, z = data
    seen = []

    class ObservedSelector(Selector):
        def fit(self, X, y=None):
            seen.append(tuple(X.index))
            return super().fit(X, y)

    p = MLPipeline([("select", ObservedSelector(task="classification", k=2)), ("model", Model())])
    # The local observer cannot be pickled. A missing measurement must be explicit.
    with pytest.warns(UserWarning, match="Cannot measure model size"):
        report = Benchmark({"candidate": p}, cv=3, seeds=(17,)).run(X, z)
    assert report.to_frame().model_bytes.isna().all()
    expected = [tuple(X.index[a]) for a, _ in folds(X, z, "classification", 3, 17)]
    assert seen == expected


def test_task_guard(data):
    X, _, z = data
    with pytest.raises(ContractError, match="Task mismatch"):
        MLPipeline([("select", Selector(task="regression")), ("model", Model())]).fit(X, z)
