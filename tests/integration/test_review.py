import json

import numpy as np
import pytest

import foldscope as fs
from foldscope.core.policy import ExperimentalWarning
from foldscope.core.results import Report
from foldscope.preprocessing.numeric import NumericTransform
from foldscope.uncertainty import Conformal


def test_independent_review_and_reports(data, tmp_path):
    X, _, y = data
    train, test = X[:100], X[100:]
    challenger = fs.Model("majority").fit(train, y[:100])
    rules = (fs.Rule("accuracy", 0.6, "min", 0.7), fs.Rule("brier", 0, section="calibration"))
    validator = fs.IndependentValidation(
        rules,
        checks=("quality", "covariate", "uncertainty", "repeatability", "importance"),
        metrics={"custom_error": lambda a, b: np.mean(a != b)},
    )
    model = fs.MLPipeline(
        [("scale", NumericTransform("robust")), ("model", fs.Model())],
        policy={"warnings_mode": "standard"},
    )
    assert model.preview().to_frame().enabled.all()
    run = fs.Experiment.run(
        model,
        train,
        y[:100],
        test,
        y[100:],
        validator=validator,
        groups=test.a > 0,
        challenger=challenger,
        replicas=(challenger,),
        radius={"a": 0.01},
        cases={"shock": test.assign(a=2.0)},
        reference_y=y[:100],
        baseline={"accuracy": 0.8},
        evidence={"reviewer": "<script>alert(0)</script>"},
    )
    assert not hasattr(model, "ready_")
    assert run.model.intermediate(test)["scale"].index.equals(test.index)
    df = run.review.to_frame()
    assert {
        "quality",
        "comparison",
        "importance",
        "subgroup",
        "stress",
        "robustness",
        "label_marginal",
        "stability",
        "governance",
    } <= set(df.section)
    assert df.query("section=='performance' and metric=='accuracy'").status.item() == "pass"
    assert df.query("section=='calibration' and metric=='brier'").status.item() == "fail"
    assert "inconclusive" in set(df.status)
    dest = run.save(tmp_path / "review")
    assert json.loads((dest / "manifest.json").read_text())["data"]["train"] == fs.fingerprint(
        train, y[:100]
    )
    assert "<script>" not in (dest / "review.html").read_text()
    assert json.loads((dest / "metrics.json").read_text()) == run.review.to_dict()
    with pytest.raises(FileExistsError):
        run.save(dest)
    single = run.review.select(section="performance")
    assert single.compare(single).difference.dropna().eq(0).all()


def test_overlap_and_chronology(data):
    X, y, z = data
    model = fs.Model().fit(X[:80], z[:80])
    verify = fs.IndependentValidation()
    for sample in (X[:12], X[90:100]):
        with pytest.raises(fs.ContractError):
            verify.validate(model, X[80:110], sample, z.loc[sample.index])
    with pytest.raises(fs.ContractError):
        verify.validate(model, X[:80], X[100:], z[100:], groups=z[100:][::-1])
    with pytest.raises(fs.ContractError):
        fs.Experiment.run(fs.Model(), X[80:], z[80:], X[:80], z[:80], temporal=True)
    with pytest.raises(fs.ContractError):
        verify.validate(model, X[:80], X[100:], z[100:], challenger=fs.Model().fit(X, z))
    with pytest.raises(fs.ContractError):
        verify.validate(model, X[:80], X[100:], z[100:], entity="unknown")


def test_coverage_independence_and_temporal_blocks(data):
    X, y, _ = data
    model = fs.Model("ols", "regression").fit(X[:70], y[:70])
    cal = Conformal().calibrate(model, X[70:110], y[70:110])
    validator = fs.IndependentValidation(block=4, repeats=100)
    with pytest.raises(fs.ContractError, match="calibration"):
        validator.validate(model, X[:70], X[90:], y[90:], conformal=cal)
    result = validator.validate(model, X[:70], X[110:], y[110:], temporal=True, conformal=cal)
    assert result.select(section="uncertainty").rows[0]["block"] == 4
    assert 0 <= result.select(metric="coverage").rows[0]["value"] <= 1


def test_sparse_categories_and_small_groups(data):
    X, _, z = data
    X = X.assign(account=np.arange(len(X)).astype(str))
    from foldscope.validation.evidence import drift

    checks = drift(X[:90], X[90:], 0.05)
    assert checks[-1]["status"] == "inconclusive"
    checks = fs.IndependentValidation().validate(
        fs.Model().fit(data[0][:100], z[:100]),
        data[0][:100],
        data[0][100:],
        z[100:],
        groups=X.account[100:],
    )
    assert set(checks.select(section="subgroup").to_frame().status) == {"inconclusive"}


def test_paired_leaderboard(data):
    X, y, _ = data
    candidates = {k: fs.Model(k, "regression") for k in ("mean", "ols")}
    result = fs.Benchmark(candidates, cv=2).run(X, y, scorers={"bias": lambda y, p: (p - y).mean()})
    assert result.leaderboard("mae", higher_is_better=False).index[0] == "ols"
    assert "bias" in result.to_frame()


@pytest.mark.optional
def test_plot_and_pdf(tmp_path):
    pytest.importorskip("reportlab")
    pytest.importorskip("matplotlib")
    result = Report([dict(section="quality", metric="overlap", value=2)])
    assert result.plot().get_title(loc="left") == "Value"
    assert result.report(tmp_path / "review.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.optional
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabm_cpu(data, task, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabm")
    X, y, z = data
    labels = y if task == "regression" else z.map({0: "low", 1: "high"})
    model = fs.Model("tabm", task, options={"epochs": 3, "k": 4}, budget=fs.Budget(batch_size=16))
    state = torch.random.get_rng_state().clone()
    with pytest.warns(ExperimentalWarning):
        run = fs.Experiment.run(
            model,
            X[:120],
            labels[:120],
            X[120:],
            labels[120:],
            validator=fs.IndependentValidation(checks=()),
        )
    assert any(w["category"] == "ExperimentalWarning" for w in run.manifest["warnings"])
    assert torch.equal(state, torch.random.get_rng_state())
    with pytest.warns(ExperimentalWarning):
        model.fit(X[:120], labels[:120])
    np.testing.assert_array_equal(model.predict(X[120:]), run.model.predict(X[120:]))
    if task == "classification":
        np.testing.assert_allclose(model.predict_proba(X[120:]).sum(1), 1)
    else:
        assert np.isfinite(model.predict(X[120:])).all()


@pytest.mark.optional
def test_diagnostic_charts(data):
    plt = pytest.importorskip("matplotlib.pyplot")
    X, y, z = data
    for model, target, count in [(fs.Model(), z, 4), (fs.Model("ols", "regression"), y, 2)]:
        model.fit(X[:100], target[:100])
        figure = fs.diagnostic_plot(model, X[100:], target[100:])
        assert len(figure.axes) == count
        plt.close(figure)
        with pytest.raises(fs.ContractError):
            fs.diagnostic_plot(model, X[:30], target[:30])


def test_policy_hierarchy_json(data):
    X, y, z = data
    pipeline = fs.MLPipeline.from_config(
        {
            "policy": {"budget": {"seed": 100, "memory_mb": 125}},
            "steps": [{"name": "model", "algorithm": "logistic"}],
        },
        fs.default_registry(),
    )
    with fs.configure(budget=fs.Budget(jobs=2, memory_mb=2048, seed=10)):
        pipeline.fit(X, z)
        assert pipeline.model_.resolved_seed_ == 100
        assert pipeline.model_.resources_["budget"]["jobs"] == 2
        assert fs.settings().budget.memory_mb == 2048
        pipeline.set_params(model__seed=99).fit(X, z)
        assert pipeline.model_.resolved_seed_ == 99
        assert pipeline.clone().policy == pipeline.policy


def test_no_independent_p_values_for_ordered_data(data):
    X, y, _ = data
    model = fs.Model("ols", "regression").fit(X[:100], y[:100])
    report = fs.IndependentValidation().validate(
        model, X[:100], X[100:], y[100:], reference_y=y[:100], temporal=True
    )
    assert report.select(section="covariate").to_frame().p_value.isna().all()
    assert report.select(section="uncertainty").rows[0]["status"] == "inconclusive"
