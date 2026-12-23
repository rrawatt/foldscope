"""Training-only diagnostics. No automatic fitting, treatment or row deletion."""

from typing import Any

import numpy as np
import pandas as pd

from .core.base import ContractError
from .core.data import frame, target
from .core.resources import preflight
from .core.results import Report


def diagnose(
    X: pd.DataFrame,
    y: Any = None,
    *,
    task: str | None = None,
    temporal: bool = False,
    correlation_limit: int = 200,
) -> Report:
    """Heuristic screens. Supply development rows only. Thresholds are not hypothesis tests."""
    frame(X, missing=True)
    if correlation_limit < 1 or (y is not None and task not in {"classification", "regression"}):
        raise ContractError("Specify a supervised task with y and a positive correlation limit")
    rows: list[dict[str, Any]] = []

    def add(
        metric: str,
        value: Any,
        feature: str,
        reason: str,
        action: str,
        alternative: str,
        caveat: str,
        source: str = "Training sample heuristic",
    ) -> None:
        rows.append(
            dict(
                section="guidance",
                metric=metric,
                value=value,
                feature=feature,
                reason=reason,
                recommendation=action,
                alternative=alternative,
                limitation=caveat,
                reference=source,
            )
        )

    n, d = X.shape
    memory = int(X.memory_usage(deep=True).sum())
    plan = preflight(memory, device="cpu")
    rows.append(
        dict(
            section="sample",
            rows=n,
            columns=d,
            duplicates=int(X.duplicated().sum()),
            input_bytes=memory,
            estimated_bytes=plan["estimated_ram"],
            over_budget=plan["exceeds_estimate_budget"],
        )
    )
    if d >= n:
        add(
            "wide",
            d / n,
            "*",
            "Fewer observations than parameters can make estimates unstable",
            "Cross-validate regularisation",
            "Reduce features inside folds",
            "Projection can obscure attribution",
        )
    if X.duplicated().any():
        add(
            "duplicates",
            int(X.duplicated().sum()),
            "*",
            "Repeated records can span splits",
            "Review record identity and group splits",
            "Retain verified repeats",
            "Repeated values can be legitimate",
        )
    if plan["exceeds_estimate_budget"]:
        add(
            "resources",
            plan["estimated_ram"],
            "*",
            "Working copies exceed RAM estimate",
            "Reduce batch size",
            "Increase budget after review",
            "Native allocations may be larger",
        )
    labels = target(X, y) if y is not None else None
    if labels is not None and task == "classification":
        freq = pd.Series(labels).value_counts(normalize=True)
        if len(freq) < 2:
            raise ContractError("At least two classes required")
        if freq.min() < 0.1:
            add(
                "minority_share",
                float(freq.min()),
                "target",
                "Accuracy can conceal minority errors",
                "Inspect recall and precision-recall curves",
                "Evaluate cost weighting on training folds",
                "Reassess probability calibration",
                "Saito and Rehmsmeier 2015",
            )
    if temporal:
        add(
            "chronology",
            X.index.is_monotonic_increasing,
            "*",
            "Dependence can invalidate shuffled validation",
            "Use ordered walk-forward splits",
            "Purge overlapping label horizons",
            "Row order alone cannot establish feature availability",
        )
    numbers = X.select_dtypes(include="number").astype(float)
    for k, col in X.items():
        missing = float(col.isna().mean())
        count = col.nunique()
        rows.append(
            dict(
                section="schema",
                feature=k,
                dtype=str(col.dtype),
                unique=count,
                missing_fraction=missing,
            )
        )
        if missing:
            add(
                "missing",
                missing,
                k,
                "Missingness may be informative",
                "Investigate availability and fit imputation within folds",
                "Use a compatible native backend",
                "Indicators can encode operational bias. Mechanism unknown",
                "Rubin 1976",
            )
        if count < 2:
            add(
                "constant",
                count,
                k,
                "No observed variation",
                "Investigate ingestion and missingness",
                "Exclude after review",
                "Future variability remains possible",
            )
        elif k not in numbers and count > max(20, n // 5):
            add(
                "cardinality",
                count,
                k,
                "Potential ID or sparse categories",
                "Check entity splits and ordered encoding",
                "Pool rare levels",
                "Target encoding requires training-only statistics",
            )
        if labels is not None:
            paired = pd.DataFrame({"x": col.to_numpy(), "y": labels}).dropna()
            if len(paired) and (paired.x.astype(str) == paired.y.astype(str)).all():
                add(
                    "target_copy",
                    1,
                    k,
                    "Feature equals observed outcome",
                    "Quarantine and review provenance",
                    "Reconstruct at decision time",
                    "Coincidence possible on tiny samples",
                )
            elif (
                task == "classification"
                and 1 < count <= min(50, n // 5)
                and len(paired) > 1
                and paired.groupby("x").y.nunique().max() == 1
            ):
                add(
                    "target_proxy",
                    count,
                    k,
                    "Feature determines training labels",
                    "Review collection timestamp",
                    "Evaluate without this feature",
                    "Perfect association is not proof of leakage",
                )
            elif (
                task == "regression"
                and k in numbers
                and count > 1
                and len(paired) > 2
                and paired.y.nunique() > 1
            ):
                corr = paired.x.astype(float).corr(paired.y.astype(float))
                if abs(corr) > 0.995:
                    add(
                        "target_proxy",
                        corr,
                        k,
                        "Near-perfect outcome association",
                        "Check derivation",
                        "Exclude in sensitivity test",
                        "Strong association can be genuine",
                    )
        if k not in numbers or count < 2:
            continue
        a = numbers[k].dropna()
        mad = (a - a.median()).abs().median()
        if mad > 0:
            fraction = float(((a - a.median()).abs() > 3.5 * 1.4826 * mad).mean())
            if fraction:
                add(
                    "tail_fraction",
                    fraction,
                    k,
                    "Large robust deviations",
                    "Review tails without deletion",
                    "Use robust scaling",
                    "Rare losses may be the signal",
                    "Iglewicz and Hoaglin 1993",
                )
        if len(a) > 2 and abs(a.skew()) > 1:
            add(
                "skewness",
                a.skew(),
                k,
                "Heavy asymmetry",
                "Check a Yeo-Johnson transform in folds",
                "Keep original scale",
                "Trees may gain little",
                "Yeo and Johnson 2000",
            )
        if temporal and len(a) >= 10 and abs(a.autocorr()) > 0.5:
            add(
                "lag_one",
                a.autocorr(),
                k,
                "Adjacent values are associated",
                "Check lag construction",
                "Use expanding windows",
                "Trend and missing gaps may confound dependence",
            )
    if 1 < numbers.shape[1] <= correlation_limit:
        corr = numbers.corr().abs()
        for i, j in zip(*np.where(np.triu(corr.to_numpy(), 1) > 0.95), strict=True):
            add(
                "collinearity",
                corr.iloc[i, j],
                f"{corr.columns[i]} / {corr.columns[j]}",
                "Strong linear association",
                "Evaluate ridge",
                "Choose one feature using training folds",
                "Pairwise screening misses higher-order dependencies",
            )
    elif numbers.shape[1] > correlation_limit:
        add(
            "correlation_skipped",
            numbers.shape[1],
            "*",
            "Quadratic matrix cost",
            "Inspect selected columns",
            "Increase correlation_limit",
            "No pairwise screen performed",
        )
    return Report(rows)
