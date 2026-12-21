"""Disk-backed AutoGluon on development data."""

from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Self

import numpy as np
import pandas as pd

from ..core.base import Component, ContractError, require
from ..core.config import Budget
from ..core.data import Schema, frame, target


class AutoML(Component):
    def __init__(
        self,
        directory: str,
        task: str = "classification",
        budget: Budget = Budget(seconds=60),
        families: tuple[str, ...] = ("GBM",),
    ):
        self.directory = directory
        self.task = task
        self.budget = budget
        self.families = families

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        frame(X, missing=True)
        labels = target(X, y)
        if (
            "_target" in X
            or self.task not in ("classification", "regression")
            or not self.families
            or not set(self.families) <= {"GBM", "CAT", "XGB"}
        ):
            raise ContractError("Invalid task, family or reserved target column")
        if self.budget.device != "cpu":
            raise ContractError("AutoML wrapper uses CPU")
        ag = require("autogluon.tabular", "automl")
        problem = (
            "regression"
            if self.task == "regression"
            else ("binary" if len(np.unique(labels)) == 2 else "multiclass")
        )
        Path(self.directory).mkdir(parents=True, exist_ok=True)
        path = Path(mkdtemp(dir=self.directory)) / "predictor"
        self.backend_ = ag.TabularPredictor(
            label="_target", problem_type=problem, path=str(path), verbosity=1
        )
        self.backend_.fit(
            X.assign(_target=labels),
            time_limit=self.budget.seconds,
            num_cpus=self.budget.jobs,
            num_gpus=0,
            memory_limit=self.budget.memory_mb / 1024,
            hyperparameters={k: {} for k in self.families},
            fit_weighted_ensemble=False,
            raise_on_model_failure=True,
        )
        self.training_index_ = X.index.copy()
        self.schema_ = Schema.infer(X)
        if self.task == "classification":
            self.classes_ = np.asarray(self.backend_.class_labels)
        self.ready_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        self.schema_.validate(X)
        return np.asarray(self.backend_.predict(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check()
        self.schema_.validate(X)
        if self.task != "classification":
            raise ContractError("Classifier required")
        return np.asarray(self.backend_.predict_proba(X))
