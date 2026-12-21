"""Input distribution tests. None of these identify a change in P(Y|X)."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score

from ..core.base import ContractError
from ..core.config import Budget
from ..core.data import frame
from ..core.results import TestResult


def vector(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ContractError("Nonempty finite vector required")
    return a


def ks(reference: Any, current: Any, alpha: float = 0.05) -> TestResult:
    test = ks_2samp(vector(reference), vector(current))
    return TestResult(
        "KS",
        test.statistic,
        test.pvalue,
        "Independent samples, continuous CDFs",
        test.statistic,
        alpha,
    )


def categorical(reference: Any, current: Any, alpha: float = 0.05) -> TestResult:
    counts = (
        pd.concat(
            [pd.Series(x).value_counts(dropna=False) for x in (reference, current)],
            axis=1,
        )
        .fillna(0)
        .to_numpy()
    )
    counts = counts[counts.sum(axis=1) > 0]
    if len(counts) < 2 or (counts.sum(axis=0) == 0).any():
        raise ContractError("Need two samples and multiple categories")
    stat, p, _, expected = chi2_contingency(counts, correction=False)
    if expected.min() < 5:
        raise ContractError("Expected counts below five. Pool sparse levels before testing.")
    return TestResult(
        "chi-square",
        stat,
        p,
        "Independent counts, fixed categories",
        np.sqrt(stat / counts.sum()),
        alpha,
    )


def psi(reference: Any, current: Any, bins: int = 10, smoothing: float = 0.5) -> TestResult:
    ref = vector(reference)
    if bins < 2 or smoothing <= 0:
        raise ContractError("Invalid binning")
    edges = np.r_[-np.inf, np.unique(np.quantile(ref, np.arange(1, bins) / bins)), np.inf]
    a, b = [np.histogram(x, edges)[0] + smoothing for x in (ref, vector(current))]
    a, b = a / a.sum(), b / b.sum()
    stat = float((np.log(b / a) * (b - a)).sum())
    return TestResult(
        "PSI",
        stat,
        None,
        "Descriptive, reference quantile bins with smoothed counts",
        stat,
    )


def shift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    method: str = "mmd",
    permutations: int = 199,
    alpha: float = 0.05,
    budget: Budget = Budget(),
) -> TestResult:
    if (
        not frame(reference, numeric=True).columns.equals(frame(current, numeric=True).columns)
        or permutations < 1
    ):
        raise ContractError("Check schemas and permutation count")
    x = np.vstack([reference, current])
    n = len(reference)
    m = len(current)
    if method == "classifier":
        y = np.r_[np.zeros(n), np.ones(m)]
        if min(n, m) < 3:
            raise ContractError("Need at least three rows per sample")
        score, _, p = permutation_test_score(
            LogisticRegression(max_iter=1000),
            x,
            y,
            scoring="roc_auc",
            cv=StratifiedKFold(3, shuffle=True, random_state=budget.seed),
            n_permutations=permutations,
            random_state=budget.seed,
            n_jobs=budget.jobs,
        )
        return TestResult(
            "classifier AUC",
            score,
            p,
            "IID exchangeable rows under null",
            score - 0.5,
            alpha,
        )
    if method != "mmd":
        raise ContractError(method)
    budget.check_bytes(40 * len(x) ** 2)
    d = pdist(x, "sqeuclidean")
    scale = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    gram = np.exp(-squareform(d) / (2 * scale))
    w = np.r_[np.full(n, 1 / n), np.full(m, -1 / m)]
    rng = np.random.default_rng(budget.seed)
    stat = float(w @ gram @ w)
    count = 0
    for _ in range(permutations):
        v = rng.permutation(w)
        count += int(v @ gram @ v >= stat - 1e-14)
    return TestResult(
        "RBF MMD squared",
        stat,
        (count + 1) / (permutations + 1),
        "Exchangeable independent rows, pooled median bandwidth",
        stat,
        alpha,
    )
