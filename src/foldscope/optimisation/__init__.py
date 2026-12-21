"""Search over development data only. Scorers receive fitted model, held-out X and y."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import ContractError, require
from ..core.config import Budget
from ..core.data import frame, target
from ..core.results import Report
from .splits import folds


def optimise(
    objective: Callable[..., Any],
    budget: Budget = Budget(),
    method: str = "tpe",
    directions: tuple[str, ...] = ("maximize",),
) -> Any:
    """General black-box search. For ASHA report intermediate values and check should_prune."""
    opt = require("optuna", "optimisation")
    if method == "gp":
        require("torch", "deep-learning")
    samplers = {
        "tpe": opt.samplers.TPESampler,
        "asha": opt.samplers.TPESampler,
        "gp": opt.samplers.GPSampler,
        "nsga2": opt.samplers.NSGAIISampler,
    }
    if method not in samplers or (len(directions) > 1 and method != "nsga2"):
        raise ContractError("Use nsga2 for multiple objectives")
    pruner = (
        opt.pruners.SuccessiveHalvingPruner(min_resource=1)
        if method == "asha"
        else opt.pruners.NopPruner()
    )
    study = opt.create_study(
        directions=list(directions),
        sampler=samplers[method](seed=budget.seed),
        pruner=pruner,
    )
    study.optimize(objective, n_trials=budget.trials, timeout=budget.seconds, n_jobs=budget.jobs)
    return study


class Search:
    def __init__(
        self,
        model: Any,
        space: Callable[[Any], dict[str, Any]],
        cv: Any = 5,
        budget: Budget = Budget(),
        scorer: Callable[..., float] | None = None,
        direction: str = "maximize",
        method: str = "tpe",
    ):
        self.model = model
        self.space = space
        self.cv = cv
        self.budget = budget
        self.scorer = scorer
        self.direction = direction
        self.method = method

    def _score(self, model: Any, X: pd.DataFrame, y: np.ndarray) -> float:
        return float(self.scorer(model, X, y) if self.scorer else model.score(X, y))

    def fit(self, X: pd.DataFrame, y: Any) -> "Search":
        labels = target(frame(X, missing=True), y)
        splits = folds(X, y, self.model.task, self.cv, self.budget.seed)
        candidates: dict[int, dict[str, Any]] = {}

        def evaluate(trial: Any) -> float:
            params = self.space(trial)
            candidates[trial.number] = params
            scores = []
            for i, (a, b) in enumerate(splits):
                fitted = clone(self.model).set_params(**params).fit(X.iloc[a], labels[a])
                scores.append(self._score(fitted, X.iloc[b], labels[b]))
                if self.method == "asha":
                    trial.report(float(np.mean(scores)), i + 1)
                    if trial.should_prune():
                        raise require("optuna", "optimisation").TrialPruned()
            return float(np.mean(scores))

        study = optimise(evaluate, self.budget, self.method, (self.direction,))
        best = candidates[study.best_trial.number]
        self.best_model_ = clone(self.model).set_params(**best).fit(X, labels)
        self.best_params_ = best
        self.study_ = study
        return self

    def nested(self, X: pd.DataFrame, y: Any, outer: Any = 5) -> Report:
        from copy import copy

        labels = target(X, y)
        rows = []
        if not isinstance(outer, int) and isinstance(self.cv, int):
            raise ContractError("Supply explicit inner splits for custom outer validation")
        for i, (a, b) in enumerate(folds(X, y, self.model.task, outer, self.budget.seed)):
            inner = copy(self).fit(X.iloc[a], labels[a])
            rows.append(
                dict(
                    fold=i,
                    score=self._score(inner.best_model_, X.iloc[b], labels[b]),
                    params=inner.best_params_,
                )
            )
        return Report(rows)
