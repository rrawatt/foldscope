import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from foldscope import DependencyError, check_dependencies
from foldscope.core import dependencies


def test_runtime_extras_match_packaging():
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    assert set(dependencies._EXTRAS) == set(project["optional-dependencies"]) - {"dev"}


@pytest.mark.parametrize("version", ["3.12.0", "3.13.5", "3.14.2"])
def test_timeseries_install_requirements(version):
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    assert version in SpecifierSet(project["requires-python"])
    minor = version.rsplit(".", 1)[0]
    environment = {"python_version": minor, "python_full_version": version}
    requirements = map(Requirement, project["optional-dependencies"]["timeseries"])
    active = {r.name for r in requirements if not r.marker or r.marker.evaluate(environment)}
    assert {"pmdarima", "statsmodels", "lightgbm"} <= active
    diagnostics = {"hmmlearn", "ruptures"}
    if minor == "3.14":
        assert active.isdisjoint(diagnostics)
    else:
        assert diagnostics <= active


@pytest.mark.parametrize(
    ("module", "extra", "package"),
    [
        ("torch", "deep-learning", "torch"),
        ("umap", "features", "umap-learn"),
        ("interpret.glassbox", "explainability", "interpret-core"),
        ("dice_ml", "counterfactual", "dice-ml"),
        ("hmmlearn.hmm", "timeseries", "hmmlearn"),
        ("chronos", "chronos", "chronos-forecasting"),
    ],
)
def test_install_guidance(monkeypatch, module, extra, package):
    def unavailable(name):
        raise ModuleNotFoundError(name=name.split(".")[0])

    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=unavailable))
    with pytest.raises(DependencyError) as caught:
        dependencies.require(module, extra)
    exc = caught.value
    assert exc.name == module and exc.extra == extra and exc.package == package
    assert package in str(exc)
    assert f'python -m pip install ".[{extra}]"' in str(exc)
    assert exc.__suppress_context__


def test_preflight_is_non_throwing_and_scoped(monkeypatch):
    loaded = []

    def load(name):
        loaded.append(name)
        if name in ("ruptures", "hmmlearn.hmm"):
            raise ModuleNotFoundError(name=name.partition(".")[0])

    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=load))
    monkeypatch.setattr(dependencies, "sys", SimpleNamespace(version_info=(3, 14, 2)))
    result = check_dependencies("timeseries")
    assert set(result) == {"hmmlearn.hmm", "ruptures"}
    assert "PELT" in result["ruptures"] and "HMM" in result["hmmlearn.hmm"]
    assert all("3.14" in text and "3.13" in text for text in result.values())
    assert "torch" not in loaded
    assert check_dependencies("trees") == {}
    with pytest.raises(ValueError, match="Unknown runtime extra"):
        check_dependencies("typo")


@pytest.mark.parametrize(
    "failure",
    [OSError("missing libgomp"), ModuleNotFoundError("missing subdependency", name="other")],
)
def test_broken_backend_preserves_cause(monkeypatch, failure):
    def load(name):
        raise failure

    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=load))
    with pytest.raises(DependencyError, match="pip check") as caught:
        dependencies.require("lightgbm", "trees")
    assert caught.value.__cause__ is failure
    assert str(failure) in str(caught.value)
    assert "Missing optional dependency" not in str(caught.value)
