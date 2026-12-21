import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from foldscope import ContractError, Model
from foldscope.evaluation import classification, clustering, forecast, intervals, regression
from foldscope.evaluation.special import causal, recommendation, risk, synthetic
from foldscope.finance import covariance, european, portfolio
from foldscope.finance.risk import tail_risk
from foldscope.models import DensityClusters
from foldscope.monitoring import categorical, ks, psi, shift
from foldscope.monitoring.streams import LossMonitor
from foldscope.optimisation.splits import WalkForward, folds
from foldscope.timeseries import lags
from foldscope.timeseries.bvar import BayesianVAR
from foldscope.timeseries.state import kalman
from foldscope.uncertainty.ensemble import DeepEnsemble
from foldscope.validation.statistics import bootstrap, delong, diebold_mariano, var_backtest


def test_classification():
    y = [1, 1, 0, 0]
    s = [0.9, 0.6, 0.7, 0.1]
    m = classification(y, [1, 1, 1, 0], s)
    assert m["roc_auc"] == 0.75 and m["gini"] == 0.5
    assert m["brier"] == pytest.approx(0.1675)
    assert m["ks"] == 0.5
    assert np.isnan(classification([1, 1], [1, 0], [0.9, 0.1], classes=[0, 1])["roc_auc"])
    with pytest.raises(ContractError):
        classification(y, y, [2, 1, 0, 0])
    assert classification(["a", "b", "c"], ["a", "b", "c"], np.eye(3))["roc_auc"] == 1


def test_metrics(data):
    a, b = [1, 2, 3], [1, 2, 2]
    assert regression(a, b)["rmse"] == pytest.approx(1 / np.sqrt(3))
    assert np.isnan(regression([1, 1], b[:2])["r2"])
    assert forecast(a, b, [1, 2])["mase"] == pytest.approx(1 / 3)
    assert np.isnan(forecast(a, b, [1, 1])["mase"])
    assert intervals(a, [0, 1, 2], [2, 3, 4])["interval_score"] == 2
    assert risk([-0.1, 0.1, -0.5])["max_drawdown"] == pytest.approx(0.505)
    assert causal(a, a)["pehe"] == 0
    assert recommendation({"a"}, ["b", "a"], 2)["ndcg"] == pytest.approx(1 / np.log2(3))
    X = data[0]
    assert (synthetic(X, X) == 0).all()
    labels = DensityClusters().fit_predict(X)
    assert clustering(X, labels, labels)["adjusted_rand"] == 1


def test_drift(data):
    X, _, _ = data
    assert ks(X.a, X.a + 10).reject
    assert categorical([0, 1] * 40, [0] * 70 + [1] * 10).reject
    with pytest.raises(ContractError):
        categorical([0, 1], [1, 0])
    assert psi(X.a, X.a).statistic == 0 and psi(X.a, X.a).reject is None
    assert shift(X[:30], X[-30:] + 20, permutations=49).reject
    assert shift(X[:30], X[-30:] + 20, method="classifier", permutations=5).statistic > 0.95
    stream = LossMonitor(0.1, threshold=1)
    assert not stream.monitor(0.1)["degradation"]
    assert not stream.monitor(1.0)["degradation"]
    assert stream.monitor(1.0)["degradation"]


def test_paired_inference(data):
    X, _, y = data
    a, b = X.a.round(1), X.b.round(1)
    result = delong(y, a, b)
    assert result.effect == pytest.approx(roc_auc_score(y, a) - roc_auc_score(y, b))
    assert result.reject
    with pytest.raises(ContractError):
        delong(y, a, a)
    losses = np.array([1, 3, 0, 1, 3, 1])
    test = diebold_mariano(losses, np.zeros(6))
    assert test.statistic == pytest.approx(losses.mean() * np.sqrt(6) / losses.std())
    assert bootstrap(losses, block=2) == bootstrap(losses, block=2)
    assert bootstrap(np.ones(10))["lower"] == 1


def test_var():
    hits = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    tests = var_backtest(hits, 0.5, 0.8)
    assert tests["kupiec"].statistic == pytest.approx(0, abs=1e-12)
    assert tests["conditional_coverage"].statistic == pytest.approx(tests["independence"].statistic)
    assert list(var_backtest(np.zeros(10), 1.0)) == ["kupiec"]


def test_pricing():
    result = european(100, 100, 0.05, 0.2, 1, paths=200000)
    exact = 100 * norm.cdf(0.35) - 100 * np.exp(-0.05) * norm.cdf(0.15)
    assert abs(result["price"] - exact) < 4 * result["standard_error"]


def test_portfolio(data):
    X = data[0] * 0.01
    w = portfolio(X, 0.12)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert w @ covariance(X, 252) @ w <= 0.12**2 + 1e-9
    r = pd.Series(np.random.default_rng(42).normal(0, 0.01, 1000))
    tail = tail_risk(r)
    assert tail["expected_shortfall"] > tail["var"] > 0


def test_temporal(data):
    X, y, _ = data
    future = X.copy()
    future.iloc[99:] = 1e5
    pd.testing.assert_frame_equal(lags(X, window=3).iloc[:100], lags(future, window=3).iloc[:100])
    with pytest.raises(ContractError):
        lags(X, (0,))
    for a, b in folds(X, y, "regression", WalkForward(50, 5, 3, 40)):
        assert len(a) == 40 and max(a) + 4 == min(b)
    with pytest.raises(ContractError):
        list(WalkForward(20).split(X[::-1]))
    assert kalman(pd.Series([2.0, 2.0]), 0, 1).state.iloc[1] == pytest.approx(4 / 3)
    model = BayesianVAR(draws=20, order=2).fit(X)
    pd.testing.assert_frame_equal(model.forecast(4), model.forecast(4))
    assert model.forecast(4).shape == (4, 4)


def test_posterior(data):
    X, y, _ = data
    gp = Model("gp", "regression").fit(X[:25], y[:25])
    assert gp.posterior(X[:25])["std"].max() < 1e-3
    ensemble = DeepEnsemble(members=2, epochs=600).fit(X, y)
    assert (ensemble.posterior(X)["std"] > 0).all()


def test_labeled_windows(data):
    from foldscope.monitoring.outcomes import instability, labeled_windows

    X, _, y = data
    models = [Model().fit(X.iloc[s : s + 80], y.iloc[s : s + 80]) for s in (0, 40)]
    assert (instability(models, X.iloc[120:])["spread"] > 0).all()
    report = labeled_windows(y, 0.1 + 0.8 * y, y, 0.4 + 0.2 * y)
    assert report.rows[0]["reject"] is False
    assert report.rows[-1]["change"] > 0
