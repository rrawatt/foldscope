"""Supervised composition. Training uses each transformer's training-specific path."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import Component, ContractError
from ..core.data import Schema, frame, target
from ..core.policy import configure, controls
from ..core.registry import Registry
from ..core.results import Report


class MLPipeline(Component):
    def __init__(
        self,
        steps: list[tuple[str, Any]],
        disabled: tuple[str, ...] = (),
        policy: dict[str, Any] | None = None,
    ):
        self.steps = steps
        self.policy = policy
        self.disabled = disabled
        names = [k for k, _ in steps]
        if (
            not names
            or len(set(names)) != len(names)
            or any(not k or "__" in k or k in {"steps", "disabled", "policy"} for k in names)
            or not set(disabled) <= set(names)
        ):
            raise ContractError("Use unique step names and disable only known steps")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = super().get_params(deep=False)
        if deep:
            for name, obj in self.steps:
                params[name] = obj
                params.update({f"{name}__{k}": v for k, v in obj.get_params().items()})
        return params

    def set_params(self, **params: Any) -> Self:
        items = params.pop("steps", self.steps)
        if len(dict(items)) != len(items):
            raise ContractError("Duplicate step")
        steps = dict(items)
        disabled = params.pop("disabled", self.disabled)
        policy = params.pop("policy", self.policy)
        for k in list(params):
            if k in steps:
                steps[k] = params.pop(k)
        for key, val in params.items():
            root, sep, sub = key.partition("__")
            if root not in steps or not sep:
                raise ContractError(f"Unknown parameter {key}")
            steps[root] = clone(steps[root]).set_params(**{sub: val})
        validated = type(self)(list(steps.items()), tuple(disabled), policy)
        self._reset()
        self.steps, self.disabled, self.policy = (
            validated.steps,
            validated.disabled,
            validated.policy,
        )
        return self

    def enable(self, name: str, enabled: bool = True) -> Self:
        if name not in dict(self.steps):
            raise ContractError(name)
        return self.set_params(
            disabled=tuple(
                k for k, _ in self.steps if (not enabled if k == name else k in self.disabled)
            )
        )

    def remove(self, name: str) -> Self:
        if name not in dict(self.steps):
            raise ContractError(name)
        return self.set_params(
            steps=[s for s in self.steps if s[0] != name],
            disabled=tuple(k for k in self.disabled if k != name),
        )

    def _active(self) -> list[tuple[str, Any]]:
        active = [(k, v) for k, v in self.steps if k not in self.disabled]
        if not active or not all(
            callable(getattr(active[-1][1], key, None)) for key in ("fit", "predict")
        ):
            raise ContractError("Last active step must predict")
        for name, step in active[:-1]:
            if getattr(step, "task", None) in (
                "classification",
                "regression",
            ) and step.task != getattr(active[-1][1], "task", step.task):
                raise ContractError(f"Task mismatch at {name}")
            if not hasattr(step, "fit_transform") or not hasattr(step, "transform"):
                raise ContractError(f"{name} needs fit_transform and transform")
        return active

    @property
    def task(self) -> str:
        return self._active()[-1][1].task

    @property
    def classes_(self) -> Any:
        self._check()
        return self.model_.classes_

    def preview(self) -> Report:
        """Check composition and inspect unfitted parameters without backend imports."""
        self._active()
        return Report(
            [
                dict(
                    step=k,
                    component=type(s).__name__,
                    enabled=k not in self.disabled,
                    parameters=repr(s.get_params(deep=False)),
                )
                for k, s in self.steps
            ]
        )

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        with configure(**(self.policy or {})), controls():
            return self._fit(X, y)

    def _fit(self, X: pd.DataFrame, y: Any) -> Self:
        schema = Schema.infer(X)
        labels = target(X, y)
        active = self._active()
        fitted = {}
        data = X.copy()
        for i, (name, prototype) in enumerate(active):
            step = clone(prototype)
            logging.getLogger(__name__).info(
                "fit_step",
                extra={"step": name, "rows": len(X), "features": data.shape[1]},
            )
            try:
                if i < len(active) - 1:
                    data = frame(step.fit_transform(data, labels), missing=True)
                    if not data.index.equals(X.index):
                        raise ContractError("Step changed observation alignment")
                else:
                    step.fit(data, labels)
            except (ValueError, TypeError) as exc:
                raise ContractError(f"Step {name} failed: {exc}") from exc
            fitted[name] = step
        self.schema_ = schema
        self.output_schema_ = Schema.infer(data)
        self.fitted_steps_ = fitted
        self.model_ = step
        self.training_index_ = X.index.copy()
        self.ready_ = True
        return self

    def intermediate(self, X: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Transform evaluation rows only. Training-specific encodings can differ."""
        with configure(**(self.policy or {})), controls():
            return self._transform(X, True)[1]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        with configure(**(self.policy or {})), controls():
            return self._transform(X, False)[0]

    def _transform(
        self, X: pd.DataFrame, keep: bool
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        outputs: dict[str, pd.DataFrame] = {}
        self._check()
        self.schema_.validate(X)
        data = X.copy()
        for name, step in list(self.fitted_steps_.items())[:-1]:
            data = frame(step.transform(data), missing=True)
            if not data.index.equals(X.index):
                raise ContractError("Step changed observation alignment")
            if keep:
                outputs[name] = data.copy()
        self.output_schema_.validate(data)
        return data, outputs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        data = self.transform(X)
        with configure(**(self.policy or {})), controls():
            return np.asarray(self.model_.predict(data)).reshape(len(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        data = self.transform(X)
        if self.task != "classification":
            raise ContractError("Classifier required")
        with configure(**(self.policy or {})), controls():
            return np.asarray(self.model_.predict_proba(data))

    def score(self, X: pd.DataFrame, y: Any) -> float:
        data = self.transform(X)
        with configure(**(self.policy or {})), controls():
            return float(self.model_.score(data, target(X, y)))

    def clone(self) -> Self:
        return clone(self)

    def save(self, path: str | Path) -> None:
        self._check()
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Only load trusted artifacts from matching environments."""
        pipeline = joblib.load(path)
        if not isinstance(pipeline, cls):
            raise ContractError("Wrong artifact type")
        return pipeline

    @classmethod
    def from_config(cls, config: dict[str, Any], registry: Registry) -> Self:
        return cls(
            [
                (s["name"], registry.create(s["algorithm"], **s.get("params", {})))
                for s in config["steps"]
            ],
            tuple(config.get("disabled", ())),
            config.get("policy"),
        )
