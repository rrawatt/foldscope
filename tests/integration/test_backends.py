import os

import numpy as np
import pandas as pd
import pytest

from foldscope import Budget, Model
from foldscope.evaluation.special import survival
from foldscope.explainability import counterfactuals, integrated_gradients, shap_values, surrogate
from foldscope.features import Projection, Selector
from foldscope.features.extraction import relational, time_features
from foldscope.finance.risk import Volatility
from foldscope.models import CoxPH
from foldscope.models.backends import build
from foldscope.models.causal import double_ml
from foldscope.models.generative import TabDDPM
from foldscope.models.recommendation import LightGCN
from foldscope.monitoring.streams import LossMonitor
from foldscope.optimisation import Search, optimise
from foldscope.optimisation.automl import AutoML
from foldscope.preprocessing.anomaly import stl_mad
from foldscope.timeseries import Forecast
from foldscope.timeseries.state import breaks, regimes
from foldscope.validation import sobol

pytestmark = pytest.mark.optional


@pytest.mark.parametrize(
    "pkg,name,task",
    [
        ("lightgbm", "lightgbm", "classification"),
        ("lightgbm", "lightgbm", "regression"),
        ("lightgbm", "quantile", "regression"),
        ("catboost", "catboost", "classification"),
        ("catboost", "catboost", "regression"),
        ("xgboost", "weighted_xgb", "classification"),
        ("pygam", "gam", "regression"),
    ],
)
def test_model(pkg, name, task, data):
    pytest.importorskip(pkg)
    X, y, z = data
    options = (
        {"iterations": 15}
        if name == "catboost"
        else ({} if name == "gam" else {"n_estimators": 15})
    )
    if name == "catboost":
        X = X.assign(group=np.where(X.a > 0, "a", "b"))
    model = Model(name, task, options).fit(
        X[:120], z[:120] if task == "classification" else y[:120]
    )
    pred = model.predict(X[120:])
    assert pred.shape == (40,) and np.isfinite(pred).all()
    if task == "classification":
        np.testing.assert_allclose(model.predict_proba(X[120:]).sum(1), 1, atol=1e-6)
    if name == "catboost":
        assert len(model.interactions()) > 0


def test_boruta(data):
    pytest.importorskip("boruta")
    X, y, _ = data
    fit = Selector("boruta").fit(X, y)
    assert "a" in fit.transform(X)


@pytest.mark.heavy
def test_umap(data):
    pytest.importorskip("umap")
    X, _, _ = data
    assert Projection("umap").fit_transform(X).shape == (160, 2)


@pytest.mark.parametrize("name", ["featuretools", "tsfresh"])
def test_extraction(name):
    pytest.importorskip(name)
    events = pd.DataFrame(
        dict(key=[1, 1, 2, 2, 1], time=[1, 2, 1, 2, 4], amount=[1.0, 3.0, 4.0, 6.0, 999.0])
    )
    if name == "tsfresh":
        result = time_features(events, "key", "time", "amount", 2)
        assert result.loc[1, "amount__mean"] == 2
    else:
        result, features = relational(pd.DataFrame(dict(key=[1, 2])), events, "key", "time", 2)
        assert len(features) > 1 and result.loc[1, "MEAN(events.amount)"] == 2


def test_survival(data):
    pytest.importorskip("lifelines")
    X, y, _ = data
    t = np.exp(-y)
    observed = np.ones(len(t))
    hazard = CoxPH(0.1).fit(X, t, observed).predict(X)
    assert survival(t, observed, hazard) > 0.9


def test_causal(data):
    pytest.importorskip("doubleml")
    X, _, _ = data
    rng = np.random.default_rng(6)
    t = X.a + rng.normal(size=len(X))
    outcome = 1.5 * t + X.b + rng.normal(size=len(X)) * 0.1
    assert double_ml(X, t, outcome)["coef"].iloc[0] == pytest.approx(1.5, abs=0.05)


def test_sobol():
    pytest.importorskip("SALib")
    out = sobol(lambda x: x.a + 2 * x.b, dict(a=(0, 1), b=(0, 1)), samples=512)
    assert out.loc["b", "S1"] == pytest.approx(0.8, abs=0.04)


def test_adwin():
    pytest.importorskip("river")
    stream = LossMonitor(0.1, delta=0.01)
    assert any(stream.monitor(x)["adwin"] for x in [0] * 256 + [1] * 256)


@pytest.mark.parametrize(
    "pkg", ["hmmlearn", "ruptures", "arch", "pmdarima", "lightgbm", "statsmodels"]
)
def test_temporal(pkg, data):
    pytest.importorskip(pkg)
    X, _, _ = data
    if pkg == "hmmlearn":
        assert len(regimes(X)) == len(X)
    elif pkg == "ruptures":
        assert list(breaks(pd.Series(np.r_[np.zeros(60), np.ones(60)]), 1)) == [60]
    elif pkg == "arch":
        model = Volatility().fit(0.01 * X.a)
        assert 0 < model.filtered_var() < 0.1 and len(model.forecast(3)) == 3
    elif pkg == "statsmodels":
        assert len(stl_mad(X.a, 5)) == len(X)
    else:
        model = (
            Forecast("autoarima", options={"seasonal": False, "max_order": 3}).fit(X.a)
            if pkg == "pmdarima"
            else Forecast("lightgbm", column="a", options={"n_estimators": 5}).fit(X)
        )
        assert len(model.forecast(3)) == 3


def test_tuning(data):
    pytest.importorskip("optuna")
    X, y, _ = data
    search = Search(
        Model("ridge", "regression"),
        lambda t: {"options": {"alpha": t.suggest_float("alpha", 0.01, 1)}},
        cv=3,
        budget=Budget(trials=2),
    )
    search.fit(X[:100], y[:100])
    assert search.best_model_.training_index_.max() == X.index[99]
    assert len(search.nested(X, y, outer=3).rows) == 3
    study = optimise(
        lambda t: (t.suggest_float("x", 0, 1), 1 - t.params["x"]),
        Budget(trials=3),
        "nsga2",
        ("maximize", "maximize"),
    )
    assert len(study.best_trials) == 3


def test_asha():
    optuna = pytest.importorskip("optuna")

    def objective(t):
        for step in range(1, 4):
            t.report(-t.number, step)
            if t.should_prune():
                raise optuna.TrialPruned()
        return -t.number

    study = optimise(objective, Budget(trials=6), "asha")
    assert any(t.state.name == "PRUNED" for t in study.trials)


@pytest.mark.heavy
def test_gp_search():
    pytest.importorskip("torch")
    pytest.importorskip("optuna")
    study = optimise(lambda t: -(t.suggest_float("x", -1, 1) ** 2), Budget(trials=11), "gp")
    assert len(study.trials) == 11


def test_shap(data):
    pytest.importorskip("shap")
    pytest.importorskip("lightgbm")
    X, y, _ = data
    m = Model("lightgbm", "regression", {"n_estimators": 10}).fit(X[:120], y[:120])
    test = X[-3:]
    for background in [None, X[:10]]:
        exp = shap_values(m, test, background)
        np.testing.assert_allclose(exp.values.sum(1) + exp.baseline, m.predict(test), atol=1e-6)


def test_ebm(data):
    pytest.importorskip("interpret")
    X, y, _ = data
    assert len(surrogate(Model("ols", "regression").fit(X, y), X).values) >= 4


def test_dice(data):
    pytest.importorskip("dice_ml")
    X, _, z = data
    model = Model().fit(X, z)
    exp = counterfactuals(model, X, z, X[:1], 1)
    assert model.predict(exp.values[X.columns])[0] != model.predict(X[:1])[0]


def test_ig(data):
    torch = pytest.importorskip("torch")
    X, _, _ = data
    network = torch.nn.Linear(4, 1).eval()
    values = integrated_gradients(network, X[:4], steps=4).values
    np.testing.assert_allclose(
        values, X[:4].to_numpy() * network.weight.detach().numpy(), atol=1e-6
    )


def test_generative(data):
    pytest.importorskip("torch")
    X, _, _ = data
    m = TabDDPM(steps=12, epochs=2, width=16).fit(X)
    out = m.generate(12)
    assert out.shape == (12, 4) and np.isfinite(out).all().all()
    pd.testing.assert_frame_equal(out, m.generate(12))
    assert not out.equals(m.generate(12, seed=20))


def test_recommendation():
    pytest.importorskip("torch")
    events = pd.DataFrame({"user": [1, 1, 2, 3], "item": list("abcb")})
    model = LightGCN(epochs=3).fit(events)
    assert model.recommend(1).index.tolist() == ["c"]


@pytest.mark.heavy
def test_automl(data, tmp_path):
    pytest.importorskip("autogluon.tabular")
    pytest.importorskip("lightgbm")
    X, _, z = data
    m = AutoML(str(tmp_path)).fit(X[:120], z[:120])
    assert m.predict_proba(X[120:]).shape == (40, 2)


@pytest.mark.parametrize("name", ["tabicl"])
def test_foundation_contract(name, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip(name)
    for task in ["classification", "regression"]:
        model = build(name, task, 42, "cpu", {})
        assert callable(model.fit) and callable(model.predict)


@pytest.mark.network
@pytest.mark.heavy
@pytest.mark.parametrize(
    ("name", "task"),
    [
        ("tabdpt", "classification"),
        ("tabdpt", "regression"),
        ("tabicl", "classification"),
        ("tabicl", "regression"),
        ("chronos", "forecast"),
    ],
)
def test_weights(name, task, monkeypatch, tmp_path):
    path = os.getenv(f"FOLDSCOPE_{name.upper()}_{task.upper()}")
    if name == "tabdpt":
        path = os.getenv("FOLDSCOPE_TABDPT", path)
    if not path:
        pytest.skip("Provide a reviewed local checkpoint")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip(name)
    import socket

    def offline(*args, **kwargs):
        pytest.fail("Local inference attempted network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    rng = np.random.default_rng(1024)
    X = pd.DataFrame(rng.normal(size=(360, 4)), columns=list("abcd"))
    if name == "chronos":
        forecast = Forecast("chronos", checkpoint=path).fit(X.a).forecast(3)
        assert len(forecast) == 3 and np.isfinite(forecast).all()
    else:
        y = (X.a > 0).astype(int) if task == "classification" else X.a - X.b
        fitted = Model(name, task, options={"model_path": path} if path else {}).fit(
            X[:350], y[:350]
        )
        result = fitted.predict(X[-5:])
        assert result.shape == (5,) and np.isfinite(result).all()
        if name == "tabdpt" and task == "regression":
            quantiles = fitted.predict_quantiles(X[-5:])
            assert quantiles.shape == (5, 3)
            assert np.all(np.diff(quantiles.to_numpy(), axis=1) >= 0)
        if task == "classification":
            np.testing.assert_allclose(fitted.predict_proba(X[-5:]).sum(1), 1, atol=1e-5)


@pytest.mark.gpu
def test_cuda(data):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = TabDDPM(steps=10, epochs=1, budget=Budget(device="cuda")).fit(data[0])
    assert model.generate(3).shape == (3, 4)


def test_chronos_contract():
    chronos = pytest.importorskip("chronos")
    assert callable(chronos.BaseChronosPipeline.from_pretrained)
    assert callable(chronos.BaseChronosPipeline.predict_quantiles)


@pytest.mark.parametrize("classes", [2, 3])
def test_xgboost_probability_roundoff(data, classes):
    import warnings

    from foldscope.evaluation import classification

    pytest.importorskip("xgboost")
    X, _, _ = data
    y = np.arange(len(X)) % classes
    model = Model("weighted_xgb", options={"n_estimators": 12}).fit(X[:120], y[:120])
    test = X[120:]
    p = model.predict_proba(test)
    assert p.dtype == np.float64
    np.testing.assert_allclose(p.sum(1), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(p, model.backend_.predict_proba(test), rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert np.isfinite(classification(y[120:], model.predict(test), p)["log_loss"])


def test_xgboost_warns_on_training_collisions(data):
    pytest.importorskip("xgboost")
    X, _, y = data
    X = X.assign(amount=1_000_000 + np.arange(len(X)) * 0.01)
    with pytest.warns(UserWarning, match="float32.*amount"):
        Model("weighted_xgb", options={"n_estimators": 2}).fit(X, y)


def test_tabdpt_signatures():
    """Check the installed API even when weight acquisition has not been authorised."""
    from inspect import signature

    module = pytest.importorskip("tabdpt")
    for cls in [module.TabDPTClassifier, module.TabDPTRegressor]:
        signature(cls).bind(
            device="cpu", model_weight_path="local", compile=False, use_flash=False, verbose=False
        )
    controls = dict(seed=42, n_ensembles=1, context_size=None, batch_size=32)
    signature(module.TabDPTClassifier.ensemble_predict_proba).bind(None, None, **controls)
    signature(module.TabDPTRegressor.predict).bind(None, None, output_type="full", **controls)
    signature(module.distribution_quantiles).bind(None, [0.1, 0.5])
