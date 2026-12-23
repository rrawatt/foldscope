"""Explicit local experiment records. No remote tracking or raw row serialization."""

import hashlib
import json
import platform
import shutil
import subprocess
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import psutil
from sklearn.base import clone

from .core.base import ContractError
from .core.data import frame, target
from .core.policy import settings
from .core.resources import hardware
from .core.results import Report
from .validation import IndependentValidation
from .validation.evidence import split_checks


def fingerprint(X: pd.DataFrame, y: Any = None) -> str:
    """Ordered pandas fingerprints for reproducibility, not anonymisation."""
    frame(X, missing=True)
    data = hashlib.sha256(repr(list(X.dtypes.items())).encode())
    data.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    if y is not None:
        labels = pd.Series(target(X, y))
        data.update(str(labels.dtype).encode())
        data.update(pd.util.hash_pandas_object(labels, index=False).to_numpy().tobytes())
    return data.hexdigest()


def _describe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): (
                "[redacted]"
                if any(
                    s in str(k).lower()
                    for s in ("password", "token", "secret", "api_key", "credential")
                )
                else _describe(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_describe(v) for v in obj]
    if isinstance(obj, type) or callable(obj):
        return f"{obj.__module__}.{getattr(obj, '__qualname__', type(obj).__name__)}"
    if is_dataclass(obj) and not isinstance(obj, type):
        return _describe(asdict(obj))
    if isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray)):
        return dict(shape=obj.shape)
    if hasattr(obj, "get_params"):
        return dict(component=type(obj).__name__, params=_describe(obj.get_params(deep=False)))
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def _revision(repo: Path | None) -> dict[str, Any] | None:
    if repo is None:
        return None
    if not shutil.which("git"):
        raise ContractError("Git is unavailable. Omit repo or install Git.")

    def read(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    return dict(commit=read("rev-parse", "HEAD"), dirty=bool(read("status", "--porcelain")))


@contextmanager
def _observe() -> Iterator[list[warnings.WarningMessage]]:
    with warnings.catch_warnings():
        original = warnings.showwarning
        recorded: list[warnings.WarningMessage] = []

        def show(
            message: Warning | str,
            category: type[Warning],
            filename: str,
            lineno: int,
            file: Any = None,
            line: str | None = None,
        ) -> None:
            recorded.append(warnings.WarningMessage(message, category, filename, lineno))
            original(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        yield recorded


@dataclass
class Experiment:
    """One explicit train/evaluation split and a fresh clone of a supervised estimator."""

    model: Any
    review: Report
    manifest: dict[str, Any]

    @classmethod
    def run(
        cls,
        prototype: Any,
        train: pd.DataFrame,
        y_train: Any,
        evaluation: pd.DataFrame,
        y: Any,
        *,
        validator: IndependentValidation | None = None,
        repo: Path | None = None,
        split: str | None = None,
        **review_options: Any,
    ) -> "Experiment":
        if len(train.index.intersection(evaluation.index)):
            raise ContractError("Overlapping train and evaluation IDs")
        from .core.data import Schema

        Schema.infer(train).validate(evaluation)
        split_checks(
            train, evaluation, review_options.get("entity"), review_options.get("temporal", False)
        )
        ids = dict(train=fingerprint(train, y_train), evaluation=fingerprint(evaluation, y))
        model = clone(prototype)
        validator = validator or IndependentValidation()
        memory = psutil.Process()
        before = memory.memory_info().rss
        start = perf_counter()
        with _observe() as captured:
            model.fit(train, y_train)
            fitted = perf_counter()
            review = validator.validate(model, train, evaluation, y, **review_options)
            end = perf_counter()
        final = getattr(model, "model_", model)
        manifest = dict(
            data=ids,
            split=split,
            training_rows=len(train),
            evaluation_rows=len(evaluation),
            schema=train.dtypes.astype(str).to_dict(),
            config=_describe(prototype),
            policy=_describe(settings()),
            validation=_describe(vars(validator)),
            review_inputs=_describe(review_options),
            python=platform.python_version(),
            platform=platform.platform(),
            hardware=hardware(),
            resources=getattr(final, "resources_", None),
            seed=getattr(final, "resolved_seed_", None),
            checkpoint=getattr(final, "checkpoint_", None),
            git=_revision(repo),
            packages={d.name: d.version for d in metadata.distributions() if d.name},
            fit_seconds=fitted - start,
            review_seconds=end - fitted,
            rss_before=before,
            rss_after=memory.memory_info().rss,
            warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in captured],
        )
        return cls(model, review, manifest)

    def save(self, directory: str | Path) -> Path:
        """Create a new run directory. Review outputs for sensitive metadata before sharing."""
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, allow_nan=False), encoding="utf-8"
        )
        (dest / "metrics.json").write_text(self.review.to_json(), encoding="utf-8")
        self.review.report(dest / "review.html", "Independent evaluation")
        return dest
