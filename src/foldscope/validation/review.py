"""Independent review of frozen supervised predictors. Never fit or tune here."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..core.base import ContractError
from ..core.data import Schema, target
from ..core.results import Report
from ..evaluation import classification, intervals, regression
from ..monitoring import categorical, ks
from ..monitoring.outcomes import instability
from ..uncertainty import check_holdout
from .evidence import Rule, apply_rules, drift, split_checks
from .statistics import bootstrap, delong
from .stress import adversarial, scenarios

Metric = Callable[[np.ndarray, np.ndarray], float]


def _score(
    model: Any, X: pd.DataFrame, y: np.ndarray
) -> tuple[dict[str, float], np.ndarray, np.ndarray | None]:
    pred = np.asarray(model.predict(X))
    if model.task == "classification":
        p = model.predict_proba(X)
        return classification(y, pred, p, model.classes_), pred, p
    return regression(y, pred), pred, None


def _metrics(section: str, scores: dict[str, float], **details: Any) -> list[dict[str, Any]]:
    return [
        dict(
            section=section,
            metric=k,
            value=v,
            status="observed" if np.isfinite(v) else "inconclusive",
            **details,
        )
        for k, v in scores.items()
    ]


class IndependentValidation:
    """Use stable row IDs, a frozen model and disjoint evaluation observations.

    Rules assess individual findings. Subgroups are descriptive. Human review remains
    necessary for design assumptions, representativeness and deployment decisions.
    """

    def __init__(
        self,
        rules: tuple[Rule, ...] = (),
        *,
        alpha: float = 0.05,
        seed: int = 42,
        block: int = 1,
        repeats: int = 499,
        min_group: int = 20,
        checks: tuple[str, ...] = ("quality", "covariate", "uncertainty"),
        metrics: dict[str, Metric] | None = None,
    ):
        if (
            not 0 < alpha < 1
            or min_group < 2
            or block < 1
            or repeats < 2
            or not set(checks)
            <= {"quality", "covariate", "uncertainty", "repeatability", "importance"}
        ):
            raise ContractError("Check significance, sample sizes and requested checks")
        self.rules = rules
        self.alpha = alpha
        self.seed = seed
        self.block = block
        self.repeats = repeats
        self.min_group = min_group
        self.checks = checks
        self.metrics = metrics or {}

    def validate(
        self,
        model: Any,
        reference: pd.DataFrame,
        evaluation: pd.DataFrame,
        y: Any,
        *,
        groups: pd.Series | None = None,
        entity: str | None = None,
        temporal: bool = False,
        challenger: Any = None,
        replicas: tuple[Any, ...] = (),
        radius: dict[str, float] | None = None,
        cases: dict[str, pd.DataFrame] | None = None,
        conformal: Any = None,
        reference_y: Any = None,
        baseline: dict[str, float] | None = None,
        evidence: dict[str, str] | None = None,
    ) -> Report:
        X = evaluation
        if model.task not in {"classification", "regression"} or not hasattr(
            model, "training_index_"
        ):
            raise ContractError("A fitted supervised predictor with training IDs is required")
        check_holdout(model, X, model.task)
        Schema.infer(reference).validate(X)
        if not reference.index.intersection(X.index).empty:
            raise ContractError("Reference and evaluation IDs overlap")
        if temporal and model.training_index_.max() >= X.index.min():
            raise ContractError("All training and calibration IDs must precede evaluation")
        quality = split_checks(reference, X, entity, temporal)
        labels = target(X, y)
        scores, pred, p = _score(model, X, labels)
        for k, function in self.metrics.items():
            if k in scores:
                raise ContractError(f"Cannot overwrite metric {k}")
            scores[k] = float(function(labels.copy(), pred.copy()))
        rows = _metrics("performance", scores, n=len(X))
        for row in rows:
            if row["metric"] in {"ece", "brier"}:
                row["section"] = "calibration"
            if baseline and row["metric"] in baseline:
                value = baseline[row["metric"]]
                row.update(reference=value, change=row["value"] - value)
        if baseline and set(baseline) - set(scores):
            raise ContractError("Baseline metrics must match measured metrics")
        if "quality" in self.checks:
            rows.extend(quality)
        if "covariate" in self.checks:
            rows.extend(drift(reference, X, self.alpha))
        rows.extend(self._labels(reference, reference_y, labels, p))
        rows.extend(self._uncertainty(labels, pred, p, temporal))
        rows.extend(self._subgroups(model, X, labels, pred, p, groups))
        rows.extend(self._compare(model, X, labels, p, replicas, challenger, temporal))
        rows.extend(self._probe(model, X, labels, pred, radius, cases))
        rows.extend(self._coverage(model, X, labels, conformal, temporal))
        if temporal:
            for finding in rows:
                if (
                    finding["section"] in ("covariate", "label_marginal")
                    and finding.get("p_value") is not None
                ):
                    finding.update(
                        p_value=None,
                        reject=None,
                        adjusted_p=None,
                        adjusted_reject=None,
                        reason="Descriptive only. Independence cannot be assumed for ordered observations.",
                    )
        fields = (
            "conceptual_soundness",
            "representativeness",
            "implementation_review",
            "limitations",
            "monitoring",
            "reviewer",
        )
        if evidence and set(evidence) - set(fields):
            raise ContractError(f"Choose recognised review fields from {fields}")
        for item in fields:
            note = (evidence or {}).get(item, "").strip()
            rows.append(
                dict(
                    section="governance",
                    metric=item,
                    status="documented" if note else "inconclusive",
                    reason=note or "Independent evidence required",
                )
            )
        apply_rules(rows, self.rules)
        for row in rows:
            row.setdefault("status", "observed")
            row.update(task=model.task)
        return Report(rows)

    def _labels(
        self, reference: pd.DataFrame, reference_y: Any, labels: np.ndarray, p: np.ndarray | None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if reference_y is not None:
            first = target(reference, reference_y)
            test = categorical if p is not None else ks
            try:
                result = test(first, labels, self.alpha)
            except ContractError as exc:
                rows.append(
                    dict(
                        section="label_marginal",
                        metric="shift",
                        status="inconclusive",
                        reason=str(exc),
                    )
                )
            else:
                rows.append(
                    dict(
                        section="label_marginal",
                        metric="shift",
                        value=result.effect,
                        **result.record(),
                    )
                )
        return rows

    def _uncertainty(
        self, labels: np.ndarray, pred: np.ndarray, p: np.ndarray | None, temporal: bool
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        loss = (pred != labels).astype(float) if p is not None else np.abs(pred - labels)
        if "uncertainty" in self.checks:
            metric = "error_rate" if p is not None else "mae"
            if len(loss) <= self.block or (temporal and self.block == 1):
                rows.append(
                    dict(
                        section="uncertainty",
                        metric=metric,
                        status="inconclusive",
                        reason="Choose a block shorter than the sample and longer than one for ordered data",
                    )
                )
            else:
                bounds = bootstrap(
                    loss, block=self.block, repeats=self.repeats, seed=self.seed, alpha=self.alpha
                )
                rows.append(
                    dict(
                        section="uncertainty",
                        metric=metric,
                        value=bounds["estimate"],
                        **bounds,
                        confidence=1 - self.alpha,
                        block=self.block,
                        assumptions="IID losses"
                        if self.block == 1
                        else "Stationary losses with short-range dependence",
                    )
                )
        return rows

    def _subgroups(
        self,
        model: Any,
        X: pd.DataFrame,
        labels: np.ndarray,
        pred: np.ndarray,
        p: np.ndarray | None,
        groups: pd.Series | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if groups is not None:
            g = target(X, groups)
            for group in pd.unique(g):
                mask = g == group
                n = int(mask.sum())
                if n < self.min_group:
                    rows.append(
                        dict(
                            section="subgroup",
                            metric="sample_size",
                            group=str(group),
                            n=n,
                            status="inconclusive",
                            reason="Insufficient observations",
                        )
                    )
                    continue
                sub = (
                    classification(labels[mask], pred[mask], p[mask], model.classes_)
                    if p is not None
                    else regression(labels[mask], pred[mask])
                )
                if p is not None and p.shape[1] == 2:
                    sub["selection_rate"] = float(np.mean(pred[mask] == model.classes_[1]))
                rows.extend(_metrics("subgroup", sub, group=str(group), n=n))
            for key in ("selection_rate", "recall", "mae", "accuracy"):
                values = [
                    r["value"] for r in rows if r["metric"] == key and np.isfinite(r["value"])
                ]
                if len(values) > 1:
                    rows.extend(
                        _metrics(
                            "disparity",
                            {key + "_range": float(np.ptp(values))},
                            groups_compared=len(values),
                        )
                    )
        return rows

    def _compare(
        self,
        model: Any,
        X: pd.DataFrame,
        labels: np.ndarray,
        p: np.ndarray | None,
        replicas: tuple[Any, ...],
        challenger: Any,
        temporal: bool,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for other in (*replicas, *(() if challenger is None else (challenger,))):
            check_holdout(other, X, model.task)
            if temporal and other.training_index_.max() >= X.index.min():
                raise ContractError("Comparison models must predate evaluation")
            if p is not None and not np.array_equal(model.classes_, other.classes_):
                raise ContractError("Different class vocabularies")
        if challenger is not None:
            alternative, _, q = _score(challenger, X, labels)
            rows.extend(_metrics("challenger", alternative))
            if p is not None and q is not None and p.shape[1] == 2 and not temporal:
                try:
                    comparison = delong(labels == model.classes_[1], p[:, 1], q[:, 1], self.alpha)
                except ContractError as exc:
                    rows.append(
                        dict(
                            section="comparison",
                            metric="auc_difference",
                            status="inconclusive",
                            reason=str(exc),
                        )
                    )
                else:
                    rows.append(
                        dict(
                            section="comparison",
                            metric="auc_difference",
                            value=comparison.effect,
                            **comparison.record(),
                        )
                    )
        if replicas:
            spread = instability([model, *replicas], X)
            rows.extend(_metrics("stability", {"mean_prediction_std": spread["std"].mean()}))
        return rows

    def _probe(
        self,
        model: Any,
        X: pd.DataFrame,
        labels: np.ndarray,
        pred: np.ndarray,
        radius: dict[str, float] | None,
        cases: dict[str, pd.DataFrame] | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if radius:
            if not set(radius) <= set(X):
                raise ContractError("Choose existing features for perturbations")
            stress = adversarial(model, X, labels, radius)
            rows.extend(
                _metrics(
                    "robustness", {"loss_increase": float((stress.worst - stress.baseline).mean())}
                )
            )
        if cases:
            for record in scenarios(model, cases).rows:
                rows.append(
                    dict(section="stress", metric="mean_response", value=record["mean"], **record)
                )
        if "repeatability" in self.checks:
            repeat = model.predict(X)
            rows.extend(
                _metrics("implementation", {"changed_fraction": float(np.mean(pred != repeat))})
            )
        if "importance" in self.checks:
            if not callable(getattr(model, "score", None)):
                raise ContractError("Permutation importance requires a model with score()")
            from ..explainability import permutation

            impact = permutation(model, X, labels, seed=self.seed).values
            for feature, row in impact.iterrows():
                rows.append(
                    dict(
                        section="importance",
                        metric="score_decrease",
                        value=row["mean"],
                        std=row["std"],
                        feature=feature,
                    )
                )
        return rows

    def _coverage(
        self, model: Any, X: pd.DataFrame, labels: np.ndarray, conformal: Any, temporal: bool
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if conformal is not None:
            if (
                conformal.model_ is not model
                or len(conformal.training_index_.intersection(X.index))
                or (temporal and conformal.training_index_.max() >= X.index.min())
            ):
                raise ContractError(
                    "Use the same regressor and a disjoint, preceding calibration set"
                )
            interval = conformal.interval(X)
            if np.isfinite(interval.to_numpy()).all():
                rows.extend(
                    _metrics(
                        "interval",
                        intervals(labels, interval.lower, interval.upper, conformal.alpha),
                    )
                )
            else:
                rows.append(
                    dict(
                        section="interval",
                        metric="coverage",
                        status="inconclusive",
                        reason="Unbounded calibration quantile",
                    )
                )
        return rows


def validate(
    model: Any, reference: pd.DataFrame, evaluation: pd.DataFrame, y: Any, alpha: float = 0.05
) -> Report:
    """Evaluate performance and input marginals on an untouched labeled holdout."""
    return IndependentValidation(alpha=alpha, checks=("covariate",)).validate(
        model, reference, evaluation, y
    )
