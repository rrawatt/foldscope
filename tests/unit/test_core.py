import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from foldscope import Budget, Capability, ContractError, DependencyError, Model, default_registry
from foldscope.core.base import require
from foldscope.core.data import Schema, audit
from foldscope.features import Projection, Selector
from foldscope.preprocessing.anomaly import Detector
from foldscope.preprocessing.categories import OrderedEncoder
from foldscope.preprocessing.numeric import ChainedImputer, MedianImputer, NumericTransform


def test_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,foldscope; foldscope.default_registry(); assert not {'torch','shap','tabicl','tabdpt','tabm','catboost','lightgbm','optuna'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_registry():
    a, b = default_registry(), default_registry()
    assert len(a.list("classification")) >= 6
    assert a.describe("catboost_regression").categorical
    assert not a.describe("ols").probabilities
    info = Capability("custom", ("regression",))
    a.register(info, lambda: Model("ridge", "regression"))
    assert clone(a.create("custom")).algorithm == "ridge"
    with pytest.raises(ContractError):
        b.create("custom")
    with pytest.raises(ContractError):
        a.register(info, Model)
    assert a.create("ks")([0, 1], [2, 3]).statistic == 1


def test_errors():
    with pytest.raises(DependencyError, match="foldscope"):
        require("_unknown_backend_", "test")
    with pytest.raises(ContractError):
        Budget(trials=0)
    with pytest.raises(MemoryError):
        Budget(memory_mb=1).check_bytes(2**21)


def test_schema(data):
    X, y, _ = data
    s = Schema.infer(X)
    for changed in [X.iloc[:, ::-1], X.assign(a="oops"), X.assign(a=np.inf), X.iloc[[0, 0]]]:
        with pytest.raises(ContractError):
            s.validate(changed)
    with pytest.raises(ContractError):
        Model("ols", "regression").fit(X, y[::-1])
    report = audit(pd.DataFrame(dict(x=[1.0, 1.0, np.nan, np.inf])), {"x": (0, 2)})
    assert report["invalid"].x.sum() == 1 and report["duplicates"].sum() == 2
    assert report["missing"].x == 0.25


def test_missing(data):
    X, _, _ = data
    m = MedianImputer().fit(X[:100])
    observed = m.transform(X[100:].assign(a=np.nan))
    assert observed.a.eq(X.a[:100].median()).all()
    assert observed.a__missing.eq(1).all()
    with pytest.raises(ContractError):
        m.fit(X.assign(a=np.nan))
    with pytest.raises(NotFittedError):
        m.transform(X)
    train = X.copy()
    train.iloc[:10, 1] = np.nan
    chain = ChainedImputer(draws=2, iterations=2).fit(train)
    first, second = chain.transform_multiple(train)
    assert not first.equals(second)
    pd.testing.assert_frame_equal(first, chain.transform_multiple(train)[0])
    train["group"] = np.where(train.a > 0, "A", "B")
    train.loc[train.index[5:10], "group"] = None
    forest = default_registry().create("missforest", trees=10, iterations=3)
    out = forest.fit_transform(train)
    assert out.notna().all().all()
    assert set(out.group) == {"A", "B"}
    pd.testing.assert_frame_equal(out.iloc[:12], forest.transform(train.iloc[:12]))


def test_ordered_encoding():
    X = pd.DataFrame(dict(k=list("aabbba")), index=[10, 25, 1, 9, 8, 7])
    enc = OrderedEncoder(["k"])
    labels = np.array([1, 0, 1, 1, 0, 1])
    first = enc.fit_transform(X, labels)
    assert first.k.iloc[:3].tolist() == [0.5, 0.75, 0.5]
    labels[3:] = 0
    changed = enc.fit_transform(X, labels)
    pd.testing.assert_frame_equal(first[:4], changed[:4])
    assert enc.transform(pd.DataFrame({"k": ["new"]})).k.iloc[0] == 0.5


@pytest.mark.parametrize("method", ["mad", "isolation", "lof"])
def test_detectors(method, data):
    X, _, _ = data
    model = Detector(method)
    transformed = model.fit_transform(X)
    assert transformed.index.equals(X.index)
    assert model.detect(X.iloc[:1].assign(a=100)).flag.iloc[0]
    assert model.transform(X).shape == (len(X), 5)


def test_mad_zero():
    X = pd.DataFrame(dict(a=[0, 0, 0, 10]))
    assert Detector().fit(X).detect(X).flag.tolist() == [False, False, False, True]


@pytest.mark.parametrize("method", ["robust", "yeo_johnson"])
def test_scaling(data, method):
    X, _, _ = data
    out = NumericTransform(method).fit_transform(X)
    assert out.columns.equals(X.columns) and out.index.equals(X.index)


def test_features(data):
    X, y, z = data
    for method in ["elastic_net", "mutual_info"]:
        selector = Selector(method, k=2).fit(X, y)
        assert list(selector.transform(X)) == ["a", "b"]
    assert Selector(task="classification", k=1).fit(X, z).get_feature_names_out() == ["a"]
    proj = Projection(dimensions=4).fit(X)
    assert proj.explained_variance_ratio_.sum() == pytest.approx(1)
    ae = Projection("autoencoder", epochs=1500).fit(X)
    h = ae.transform(X)
    assert h.shape == (len(X), 2)
    np.testing.assert_allclose(
        h.to_numpy() @ ae.backend_.coefs_[1] + ae.backend_.intercepts_[1], ae.backend_.predict(X)
    )
    assert 0 < ae.detect(X).flag.sum() < len(X)
