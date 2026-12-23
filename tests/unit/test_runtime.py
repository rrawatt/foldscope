"""Policy, artefact and review invariants."""

import hashlib
import warnings
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import foldscope as fs
from foldscope.core.policy import ExperimentalWarning, HardwareWarning, PrecisionWarning, controls
from foldscope.core.resources import execution


def test_settings_scope_and_filters():
    before = fs.settings()
    with fs.configure(strict_numeric=True, warnings_mode="strict"):
        with pytest.raises(PrecisionWarning), controls():
            warnings.warn("precision", PrecisionWarning, stacklevel=1)
        with pytest.raises(fs.ContractError, match="Numerical"), controls():
            np.array([1.0]) / 0.0
        with fs.configure(warnings_mode="verbose"):
            assert fs.settings().strict_numeric
        assert fs.settings().warnings_mode == "strict"
    assert fs.settings() == before


def test_explicit_fallback(monkeypatch):
    monkeypatch.setattr(
        "foldscope.core.config.require",
        lambda *a: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(fs.ContractError):
        fs.Budget(device="cuda").resolve_device()
    with pytest.warns(HardwareWarning):
        assert fs.Budget(device="cuda", allow_fallback=True).resolve_device() == "cpu"


def test_limits(data, monkeypatch):
    plan = fs.preflight(2**20, budget=fs.Budget(memory_mb=1))
    with pytest.raises(MemoryError), execution(plan):
        pytest.fail("entered execution despite insufficient memory")
    # Coarse Windows clocks can return equal readings for a short CPU fit.
    clock = iter([10.0, 12.0])
    monkeypatch.setattr("foldscope.core.resources.perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError):
        fs.Model(budget=fs.Budget(seconds=1.0)).fit(data[0], data[2])


def test_offline_and_explicit_integrity(tmp_path, monkeypatch, data):
    manager = fs.Checkpoints(tmp_path)
    assert all(not m["present"] for m in manager.inspect())
    with pytest.raises(fs.ContractError, match="disabled"):
        manager.download("tabdpt", consent=True)
    with fs.configure(cache_dir=str(tmp_path)):
        with (
            pytest.warns(ExperimentalWarning),
            pytest.raises((fs.ContractError, fs.DependencyError), match="checkpoint|tabicl"),
        ):
            fs.Model("tabicl").fit(data[0], data[2])
    with fs.configure(offline=False, budget=fs.Budget(download_mb=1)):
        with pytest.raises(MemoryError):
            manager.download("tabdpt", consent=True)
    content = b"test archive"
    manager._catalog["test"] = dict(
        revision="fixed",
        repository="test",
        license="MIT",
        files=[dict(name="file", size=len(content), sha256=hashlib.sha256(content).hexdigest())],
    )
    with fs.configure(offline=False):
        with pytest.raises(fs.ContractError):
            manager.download("test")
        monkeypatch.setattr(
            "foldscope.checkpoints.urlopen", lambda *a, **k: BytesIO(content + b"!")
        )
        with pytest.warns(UserWarning), pytest.raises(fs.ContractError, match="declared"):
            manager.download("test", consent=True)
        monkeypatch.setattr("foldscope.checkpoints.urlopen", lambda *a, **k: BytesIO(content))
        with pytest.warns(UserWarning):
            path = manager.download("test", consent=True)
    assert manager.verify("test") == path
    path.write_bytes(b"x" * len(content))
    with pytest.raises(fs.ContractError, match="verification"):
        manager.verify("test")
    with pytest.raises(fs.ContractError):
        manager.remove("test")
    manager.remove("test", confirm=True)
    assert not path.exists()


def test_guidance_training_only():
    X = pd.DataFrame(
        dict(
            amount=range(100),
            scaled=np.arange(100) * 2,
            account=[str(i) for i in range(100)],
            leak=[1] * 5 + [0] * 95,
            empty=np.nan,
        )
    )
    saved = X.copy()
    report = fs.diagnose(X, X.leak, task="classification", temporal=True)
    assert {
        "cardinality",
        "collinearity",
        "target_copy",
        "lag_one",
        "missing",
        "minority_share",
    } <= set(report.to_frame().metric)
    pd.testing.assert_frame_equal(X, saved)
    assert fs.fingerprint(X) != fs.fingerprint(X[::-1])


def test_registry_contract():
    catalog = fs.default_registry()
    for item in catalog.list():
        assert item.reference and item.validation and item.integration_maturity
    for name in ("tabm", "tabicl", "tabdpt"):
        for task in ("classification", "regression"):
            entry = f"{name}_{task}"
            assert catalog.describe(entry).integration_maturity == "experimental"
            assert catalog.create(entry).task == task


def test_environment():
    results = fs.environment("tabdpt", conflicts=False).to_frame()
    assert {"numpy", "tabdpt", "Python"} <= set(results.package)
    assert not results.package.eq("torch").any()


@given(
    st.floats(min_value=-100, max_value=100, allow_nan=False),
    st.floats(min_value=-100, max_value=100, allow_nan=False),
)
def test_rule_boundaries(value, limit):
    assert (fs.Rule("a", limit, "min").assess(value) == "pass") == (value >= limit)
    assert (fs.Rule("a", limit).assess(value) == "pass") == (value <= limit)
