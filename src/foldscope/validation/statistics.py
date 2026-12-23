from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2, norm

from ..core.base import ContractError
from ..core.results import TestResult
from ..monitoring import vector


def _paired(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray]:
    x, y = vector(a), vector(b)
    if x.shape != y.shape or len(x) < 2:
        raise ContractError("Need aligned paired vectors")
    return x, y


def delong(y: Any, first: Any, second: Any, alpha: float = 0.05) -> TestResult:
    """Paired AUC placements via sorted ranks. Half credit to ties."""
    a, b = _paired(first, second)
    labels = vector(y)
    if (
        len(labels) != len(a)
        or not np.isin(labels, [0, 1]).all()
        or min(labels.sum(), len(labels) - labels.sum()) < 2
    ):
        raise ContractError("Need two cases and two controls or more")

    def placement(x: np.ndarray, other: np.ndarray) -> np.ndarray:
        sorted_ = np.sort(other)
        return (np.searchsorted(sorted_, x) + np.searchsorted(sorted_, x, side="right")) / (
            2 * len(other)
        )

    def parts(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, neg = score[labels == 1], score[labels == 0]
        return placement(pos, neg), 1 - placement(neg, pos)

    p, q = parts(a)
    r, s = parts(b)
    effect = (p - r).mean()
    variance = np.var(p - r, ddof=1) / len(p) + np.var(q - s, ddof=1) / len(q)
    if variance <= 0:
        raise ContractError("Degenerate paired AUC variance")
    z = effect / np.sqrt(variance)
    return TestResult(
        "DeLong",
        z,
        2 * norm.sf(abs(z)),
        "Same independent subjects, nondegenerate binary scores",
        effect,
        alpha,
    )


def diebold_mariano(loss_a: Any, loss_b: Any, horizon: int = 1, alpha: float = 0.05) -> TestResult:
    a, b = _paired(loss_a, loss_b)
    d = a - b
    if not 1 <= horizon < len(d):
        raise ContractError("Invalid horizon")
    u = d - d.mean()
    long_run = (
        u @ u + 2 * sum((1 - k / horizon) * (u[k:] @ u[:-k]) for k in range(1, horizon))
    ) / len(d)
    if long_run <= 0:
        raise ContractError("Degenerate loss differences")
    stat = d.mean() / np.sqrt(long_run / len(d))
    return TestResult(
        "Diebold-Mariano",
        stat,
        2 * norm.sf(abs(stat)),
        "Stationary loss differences, Bartlett HAC lag h-1, asymptotic normal",
        d.mean(),
        alpha,
    )


def bootstrap(
    values: Any,
    statistic: Callable[..., float] = np.mean,
    block: int = 1,
    repeats: int = 999,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile interval with circular moving blocks. block=1 gives IID."""
    a = vector(values)
    if not 1 <= block < len(a) or repeats < 2 or not 0 < alpha < 1:
        raise ContractError("Check sample size and bootstrap settings")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(repeats):
        starts = rng.integers(len(a), size=(len(a) + block - 1) // block)
        idx = (starts[:, None] + np.arange(block)).ravel()[: len(a)] % len(a)
        stats.append(statistic(a[idx]))
    lo, hi = np.quantile(vector(stats), [alpha / 2, 1 - alpha / 2])
    return dict(estimate=float(statistic(a)), lower=float(lo), upper=float(hi))


def var_backtest(
    losses: Any, var: Any, confidence: float = 0.99, alpha: float = 0.05
) -> dict[str, TestResult]:
    losses = vector(losses)
    thresholds = np.full(len(losses), var) if np.ndim(var) == 0 else var
    a, b = _paired(losses, thresholds)
    hits = (a > b).astype(int)
    if not 0 < confidence < 1:
        raise ContractError("Invalid confidence")

    def ll(events: float, total: float, p: float) -> float:
        return float(xlogy(events, p) + xlogy(total - events, 1 - p))

    rate = hits.mean()
    uc = max(0.0, 2 * (ll(hits.sum(), len(a), rate) - ll(hits.sum(), len(a), 1 - confidence)))
    out = {
        "kupiec": TestResult(
            "Kupiec",
            uc,
            chi2.sf(uc, 1),
            "IID Bernoulli hits under null, large sample",
            rate - (1 - confidence),
            alpha,
        )
    }
    counts = np.bincount(2 * hits[:-1] + hits[1:], minlength=4).reshape(2, 2)
    if (counts.sum(1) == 0).any() or (counts.sum(0) == 0).any():
        return out
    unrestricted = 0.0
    for row in counts:
        events = float(row[1])
        total = float(row.sum())
        unrestricted += ll(events, total, events / total)
    pooled = ll(hits[1:].sum(), len(hits) - 1, hits[1:].mean())
    ind = max(0.0, 2 * (unrestricted - pooled))
    for key, stat, df in [
        ("independence", ind, 1),
        ("conditional_coverage", ind + uc, 2),
    ]:
        out[key] = TestResult(
            "Christoffersen " + key,
            stat,
            chi2.sf(stat, df),
            "First-order Markov alternative, asymptotic, adequate transitions",
            None,
            alpha,
        )
    return out
