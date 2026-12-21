"""Named metrics with explicit task boundaries. Undefined ratios return NaN."""

from typing import Any

import numpy as np
from scipy.stats import ks_2samp
from sklearn import metrics as sk

from ..core.base import ContractError
from ..monitoring import vector


def ratio(num: float, den: float) -> float:
    return float(num / den) if den != 0 else float("nan")


def paired(y: Any, pred: Any) -> tuple[np.ndarray, np.ndarray]:
    a, b = vector(y), vector(pred)
    if a.shape != b.shape:
        raise ContractError("Unequal sample lengths")
    return a, b


def classification(
    y: Any, pred: Any, proba: Any = None, classes: Any = None, bins: int = 10
) -> dict[str, float]:
    """Positive class is classes[1]. Multiclass P/R/F1 are macro, AUC and AP one-vs-rest."""
    y, pred = np.asarray(y), np.asarray(pred)
    labels = np.asarray(classes) if classes is not None else np.unique(y)
    if (
        not len(y)
        or y.ndim != 1
        or y.shape != pred.shape
        or bins < 1
        or len(labels) < 2
        or not np.array_equal(labels, np.unique(labels))
        or not np.isin(np.r_[y, pred], labels).all()
    ):
        raise ContractError("Provide aligned labels and sorted class vocabulary")
    binary = len(labels) == 2
    kwargs = (
        {"average": "binary", "pos_label": labels[1]}
        if binary
        else {"average": "macro", "labels": labels}
    )
    result = dict(
        accuracy=sk.accuracy_score(y, pred),
        balanced_accuracy=sk.balanced_accuracy_score(y, pred)
        if len(np.unique(y)) == len(labels)
        else np.nan,
    )
    for name, metric in [
        ("precision", sk.precision_score),
        ("recall", sk.recall_score),
        ("f1", sk.f1_score),
    ]:
        result[name] = metric(y, pred, zero_division=np.nan, **kwargs)
    if proba is None:
        return result
    p = np.asarray(proba, dtype=float)
    if p.ndim == 1 and binary:
        p = np.column_stack([1 - p, p])
    if (
        p.shape != (len(y), len(labels))
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(1), 1, rtol=1e-6)
    ):
        raise ContractError("Invalid class probabilities")
    truth = y[:, None] == labels
    observed = truth[:, 1] if binary else (labels[p.argmax(1)] == y)
    confidence = p[:, 1] if binary else p.max(1)
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    result.update(
        log_loss=sk.log_loss(y, p, labels=labels),
        brier=float(np.mean(np.sum((truth - p) ** 2, axis=1)) / (2 if binary else 1)),
        ece=float(np.abs(np.bincount(ids, weights=confidence - observed)).sum() / len(y)),
    )
    auc = ap = np.nan
    if len(np.unique(y)) == len(labels):
        auc = (
            sk.roc_auc_score(truth[:, 1], confidence)
            if binary
            else sk.roc_auc_score(truth, p, average="macro")
        )
        ap = (
            sk.average_precision_score(truth[:, 1], confidence)
            if binary
            else sk.average_precision_score(truth, p, average="macro")
        )
    result.update(roc_auc=auc, average_precision=ap)
    if binary:
        result.update(
            gini=2 * auc - 1,
            ks=ks_2samp(confidence[observed], confidence[~observed]).statistic
            if np.isfinite(auc)
            else np.nan,
        )
    return result


def regression(y: Any, pred: Any, quantile: float = 0.5) -> dict[str, float]:
    a, b = paired(y, pred)
    return dict(
        mae=sk.mean_absolute_error(a, b),
        mse=sk.mean_squared_error(a, b),
        rmse=sk.root_mean_squared_error(a, b),
        r2=sk.r2_score(a, b) if np.ptp(a) > 0 else np.nan,
        median_absolute_error=sk.median_absolute_error(a, b),
        quantile_loss=sk.mean_pinball_loss(a, b, alpha=quantile),
    )


def forecast(
    y: Any, pred: Any, history: Any, season: int = 1, benchmark: Any = None
) -> dict[str, float]:
    a, b = paired(y, pred)
    train = vector(history)
    if not 1 <= season < len(train):
        raise ContractError("Insufficient history")
    base = paired(y, benchmark)[1] if benchmark is not None else np.full(len(a), train.mean())
    e = b - a
    den = np.abs(a) + np.abs(b)
    previous = np.r_[train[-1], a[:-1]]
    return dict(
        mae=np.abs(e).mean(),
        rmse=np.sqrt(np.mean(e**2)),
        mase=ratio(np.abs(e).mean(), np.abs(train[season:] - train[:-season]).mean()),
        smape=np.divide(2 * np.abs(e), den, out=np.zeros_like(e), where=den > 0).mean(),
        bias=e.mean(),
        directional_accuracy=np.mean(np.sign(b - previous) == np.sign(a - previous)),
        oos_r2=1 - ratio(e @ e, np.sum((a - base) ** 2)),
    )


def intervals(y: Any, lower: Any, upper: Any, alpha: float = 0.1) -> dict[str, float]:
    a, lo = paired(y, lower)
    _, u = paired(y, upper)
    if (lo > u).any() or not 0 < alpha < 1:
        raise ContractError("Check interval order and alpha")
    coverage = np.mean((a >= lo) & (a <= u))
    return dict(
        coverage=coverage,
        width=np.mean(u - lo),
        coverage_deviation=coverage - (1 - alpha),
        interval_score=np.mean(u - lo + 2 / alpha * (np.maximum(lo - a, 0) + np.maximum(a - u, 0))),
    )


def clustering(X: Any, clusters: Any, labels: Any = None) -> dict[str, float]:
    valid = 1 < len(np.unique(clusters)) < len(X)
    out = {
        k: fn(X, clusters) if valid else np.nan
        for k, fn in [
            ("silhouette", sk.silhouette_score),
            ("davies_bouldin", sk.davies_bouldin_score),
            ("calinski_harabasz", sk.calinski_harabasz_score),
        ]
    }
    if labels is not None:
        out["adjusted_rand"] = sk.adjusted_rand_score(labels, clusters)
    return out
