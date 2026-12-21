"""Read-only evaluation of an already fitted model."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..core.base import ContractError, require
from ..core.data import frame, target
from ..core.results import Report
from ..evaluation import classification, regression
from ..monitoring import categorical, ks
from ..uncertainty import check_holdout


def validate(
    model: Any,
    reference: pd.DataFrame,
    evaluation: pd.DataFrame,
    y: Any,
    alpha: float = 0.05,
) -> Report:
    """Compare input marginals and report predictive quality on labeled holdout rows."""
    check_holdout(model, evaluation, model.task)
    if len(reference.index.intersection(evaluation.index)) or not frame(reference).columns.equals(
        frame(evaluation).columns
    ):
        raise ContractError("Disjoint samples with matching columns required")
    labels = target(evaluation, y)
    pred = model.predict(evaluation)
    metrics = (
        classification(labels, pred, model.predict_proba(evaluation), model.classes_)
        if model.task == "classification"
        else regression(labels, pred)
    )
    rows = [dict(section="performance", metric=k, value=v) for k, v in metrics.items()]
    for name in reference:
        test = ks if pd.api.types.is_numeric_dtype(reference[name]) else categorical
        result = test(reference[name], evaluation[name], alpha)
        rows.append(dict(section="covariate", feature=name, **result.record()))
    return Report(rows)


def scenarios(model: Any, cases: dict[str, pd.DataFrame]) -> Report:
    rows = []
    if model.task == "classification" and len(model.classes_) != 2:
        raise ContractError("Scenario analysis needs regression or binary classification")
    for name, data in cases.items():
        response = (
            model.predict_proba(data)[:, 1]
            if model.task == "classification"
            else model.predict(data)
        )
        rows.append(
            dict(
                scenario=name,
                n=len(data),
                mean=np.mean(response),
                minimum=np.min(response),
                maximum=np.max(response),
            )
        )
    return Report(rows)


def adversarial(model: Any, X: pd.DataFrame, y: Any, radius: dict[str, float]) -> pd.DataFrame:
    """Worst observed loss among the original and single-coordinate +/- shocks for each row."""
    frame(X, numeric=True)
    labels = target(X, y)

    def loss(data: pd.DataFrame) -> np.ndarray:
        if model.task == "regression":
            return np.abs(labels - model.predict(data))
        idx = pd.Index(model.classes_).get_indexer(labels)
        if min(idx) < 0:
            raise ContractError("Unknown class")
        return -np.log(np.maximum(1e-15, model.predict_proba(data)[np.arange(len(data)), idx]))

    baseline = loss(X)
    worst = baseline.copy()
    for k, size in radius.items():
        if not np.isfinite(size) or size < 0:
            raise ContractError("Invalid perturbation radius")
        for sign in (-1, 1):
            worst = np.maximum(worst, loss(X.assign(**{k: X[k] + sign * size})))
    return pd.DataFrame(dict(baseline=baseline, worst=worst), index=X.index)


def sobol(
    response: Callable[[pd.DataFrame], Any],
    bounds: dict[str, tuple[float, float]],
    samples: int = 512,
    seed: int = 42,
) -> pd.DataFrame:
    """First and total indices under independent uniform inputs."""
    if (
        samples < 2
        or samples & (samples - 1)
        or not bounds
        or any(a >= b for a, b in bounds.values())
    ):
        raise ContractError("Need ordered bounds and power-of-two sample count")
    problem = dict(num_vars=len(bounds), names=list(bounds), bounds=list(bounds.values()))
    design = require("SALib.sample.sobol", "validation").sample(
        problem, samples, calc_second_order=False, seed=seed
    )
    values = np.asarray(response(pd.DataFrame(design, columns=list(bounds))), dtype=float)
    if values.shape != (len(design),) or not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ContractError("Need a finite nonconstant scalar response")
    indices = require("SALib.analyze.sobol", "validation").analyze(
        problem, values, calc_second_order=False, seed=seed
    )
    return pd.DataFrame(
        {k: indices[k] for k in ("S1", "ST", "S1_conf", "ST_conf")}, index=list(bounds)
    )
