"""Paired cross-validation on development data. Runs sequentially for timing isolation."""

import pickle
import tracemalloc
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import ContractError, require
from ..core.config import Budget
from ..core.data import frame, target
from ..core.policy import configure, settings
from ..core.results import Report
from ..evaluation import classification, regression
from ..optimisation.splits import folds
from ..validation.statistics import bootstrap


@dataclass
class BenchmarkReport(Report):
    def leaderboard(
        self, metric: str, *, higher_is_better: bool, subset: str = "all"
    ) -> pd.DataFrame:
        """Rank one measure on common finite pairs only."""
        data = self.to_frame()
        data = data.loc[data.subset == subset]
        if data.empty or metric not in data or not pd.api.types.is_numeric_dtype(data[metric]):
            raise ContractError("Specify a recorded numeric metric and subset")
        paired = data.pivot(index=["seed", "fold"], columns="candidate", values=metric)
        paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
        if paired.empty:
            raise ContractError("No common finite observations")
        return paired.agg(["mean", "std", "count"]).T.sort_values(
            "mean", ascending=not higher_is_better
        )

    def paired(self, left: str, right: str, metric: str) -> pd.DataFrame:
        """Left minus right on identical fold, seed and subset."""
        data = self.to_frame()
        if metric not in data or left == right or not {left, right} <= set(data.candidate):
            raise ContractError("Check candidates and metric")
        wide = data.pivot(index=["seed", "fold", "subset"], columns="candidate", values=metric)
        return wide[[left, right]].assign(difference=wide[left] - wide[right])

    def sensitivity(self, metric: str) -> pd.DataFrame:
        scores = self.to_frame().groupby(["candidate", "subset", "seed"])[metric].mean()
        return scores.groupby(level=[0, 1]).agg(["mean", "std", "count"])


def _seeded(candidate: Any, seed: int) -> Any:
    model = clone(candidate)
    params = {k: seed for k in model.get_params() if k.split("__")[-1] in ("seed", "random_state")}
    return model.set_params(**params)


def _measure(model: Any, X: pd.DataFrame, y: np.ndarray, test: pd.DataFrame) -> dict[str, Any]:
    if tracemalloc.is_tracing():
        raise ContractError("Benchmark needs exclusive tracemalloc access")
    params = model.get_params()
    gpu = False
    torch: Any = None
    for key, backend in params.items():
        if key.split("__")[-1] != "algorithm" or backend not in ("tabicl", "tabdpt", "tabm"):
            continue
        prefix = key.removesuffix("algorithm")
        with configure(**(params.get("policy") or {})) as cfg:
            budget = params.get(prefix + "budget") or cfg.budget
            device = params.get(prefix + "device") or budget.device
        if (
            device != "cpu"
            and Budget(device=device, allow_fallback=budget.allow_fallback).resolve_device()
            == "cuda"
        ):
            torch = require("torch", "deep-learning")
            gpu = True
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    try:
        start = perf_counter()
        model.fit(X, y)
        if gpu:
            torch.cuda.synchronize()
        fitted = perf_counter()
        pred = model.predict(test)
        proba = model.predict_proba(test) if model.task == "classification" else None
        if gpu:
            torch.cuda.synchronize()
        end = perf_counter()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    size = None
    try:
        size = len(pickle.dumps(model, protocol=5))
    except (pickle.PickleError, TypeError, AttributeError, RuntimeError) as exc:
        warnings.warn(f"Cannot measure model size: {exc}", stacklevel=2)
    return dict(
        pred=pred,
        proba=proba,
        fit_s=fitted - start,
        inference_s=end - fitted,
        python_peak_bytes=peak,
        gpu_peak_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        model_bytes=size,
    )


class Benchmark:
    def __init__(
        self,
        candidates: dict[str, Any],
        cv: Any = 5,
        seeds: tuple[int, ...] = (42,),
        budget: Budget | None = None,
    ):
        if (
            not candidates
            or not seeds
            or len(set(seeds)) != len(seeds)
            or len({m.task for m in candidates.values()}) != 1
        ):
            raise ContractError("Require a common task and distinct seeds")
        self.candidates = candidates
        self.task = next(iter(candidates.values())).task
        self.cv = cv
        self.seeds = seeds
        self.budget = budget or settings().budget

    def run(
        self,
        X: pd.DataFrame,
        y: Any,
        groups: pd.Series | None = None,
        noise: float = 0.01,
        block: int = 1,
        scorers: dict[str, Callable[[np.ndarray, np.ndarray], float]] | None = None,
    ) -> BenchmarkReport:
        frame(X, missing=True)
        labels = target(X, y)
        if groups is not None:
            target(X, groups)
        if not np.isfinite(noise) or noise < 0 or block < 1:
            raise ContractError("Nonnegative perturbation scale and positive block size required")
        self.budget.check_bytes(4 * int(X.memory_usage(deep=True).sum()))
        rows = []
        for seed in self.seeds:
            for i, (a, b) in enumerate(folds(X, y, self.task, self.cv, seed)):
                train, test = X.iloc[a], X.iloc[b]
                slices = {"all": np.ones(len(b), dtype=bool)}
                if groups is not None:
                    for g in groups.iloc[b].unique():
                        slices[f"group={g!r}"] = np.asarray(groups.iloc[b] == g)
                perturbed = test.copy()
                numeric = train.select_dtypes(include="number")
                rng = np.random.default_rng([seed, i])
                for key in numeric:
                    scale = numeric[key].std(ddof=0)
                    if pd.notna(scale):
                        perturbed[key] = test[key] + rng.normal(size=len(b)) * scale * noise
                for name, candidate in self.candidates.items():
                    model = _seeded(candidate, seed)
                    with configure(budget=self.budget):
                        run = _measure(model, train, labels[a], test)
                    pred = run.pop("pred")
                    p = run.pop("proba")
                    with configure(budget=self.budget):
                        stress = model.predict(perturbed)
                    for group, mask in slices.items():
                        actual = labels[b][mask]
                        if self.task == "classification":
                            metrics = classification(actual, pred[mask], p[mask], model.classes_)
                            losses = (actual != pred[mask]).astype(float)
                            change = np.mean(stress[mask] != pred[mask])
                        else:
                            metrics = regression(actual, pred[mask])
                            losses = np.abs(actual - pred[mask])
                            change = np.mean(np.abs(stress[mask] - pred[mask]))
                        for metric, fn in (scorers or {}).items():
                            if (
                                metric in metrics
                                or metric in run
                                or metric
                                in {
                                    "candidate",
                                    "task",
                                    "seed",
                                    "fold",
                                    "subset",
                                    "n",
                                    "noise",
                                    "config",
                                    "perturbation_change",
                                    "loss_low",
                                    "loss_high",
                                }
                            ):
                                raise ContractError(f"Reserved metric {metric}")
                            metrics[metric] = float(fn(actual.copy(), pred[mask]))
                        bounds = (
                            bootstrap(losses, block=block, seed=seed, repeats=199)
                            if len(actual) > block
                            else {}
                        )
                        rows.append(
                            dict(
                                candidate=name,
                                task=self.task,
                                seed=seed,
                                fold=i,
                                subset=group,
                                n=len(actual),
                                config=repr(model.get_params()),
                                noise=noise,
                                perturbation_change=change,
                                loss_low=bounds.get("lower"),
                                loss_high=bounds.get("upper"),
                                **run,
                                **metrics,
                            )
                        )
        return BenchmarkReport(rows)
