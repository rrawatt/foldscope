"""Policies are set before examining the independent evaluation sample."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.base import ContractError
from ..monitoring import categorical, ks, psi


@dataclass(frozen=True)
class Rule:
    """Acceptance boundary and optional early warning in the same metric units."""

    metric: str
    limit: float
    direction: str = "max"
    warning: float | None = None
    section: str = "performance"
    action: str = "Investigate the breach and obtain independent review"

    def __post_init__(self) -> None:
        if self.direction not in ("min", "max") or not self.metric or not np.isfinite(self.limit):
            raise ContractError("Specify a finite min or max boundary")
        if self.warning is not None and (
            not np.isfinite(self.warning) or self.breach(self.warning, self.limit)
        ):
            raise ContractError("Warning threshold must be on the acceptable side of the limit")

    def breach(self, value: float, limit: float) -> bool:
        return value > limit if self.direction == "max" else value < limit

    def assess(self, value: float) -> str:
        if not np.isfinite(value):
            return "inconclusive"
        if self.breach(value, self.limit):
            return "fail"
        if self.warning is not None and self.breach(value, self.warning):
            return "warning"
        return "pass"


def apply_rules(rows: list[dict[str, Any]], rules: tuple[Rule, ...]) -> None:
    seen = set()
    for rule in rules:
        key = (rule.section, rule.metric)
        if key in seen:
            raise ContractError(f"Duplicate threshold {key}")
        seen.add(key)
        matches = [r for r in rows if (r["section"], r.get("metric")) == key]
        if not matches:
            raise ContractError(f"No results match threshold {key}")
        for row in matches:
            status = rule.assess(row.get("value", np.nan))
            row.update(
                status=status,
                limit=rule.limit,
                direction=rule.direction,
                warning_at=rule.warning,
                action=None if status == "pass" else rule.action,
            )


def drift(reference: pd.DataFrame, current: pd.DataFrame, alpha: float) -> list[dict[str, Any]]:
    """Bonferroni adjustment covers the entire prespecified set of columns."""
    rows = []
    for k in current:
        a, b = reference[k].dropna(), current[k].dropna()
        numeric = pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a)
        try:
            result = ks(a, b, alpha) if numeric else categorical(a, b, alpha)
        except ContractError as error:
            rows.append(
                dict(
                    section="covariate",
                    metric="ks" if numeric else "cramers_v",
                    feature=k,
                    status="inconclusive",
                    reason=str(error),
                )
            )
            continue
        adjusted = (
            min(1, float(result.p_value) * current.shape[1]) if result.p_value is not None else None
        )
        rows.append(
            dict(
                section="covariate",
                metric="ks" if numeric else "cramers_v",
                feature=k,
                value=result.effect,
                adjusted_p=adjusted,
                adjusted_reject=adjusted is not None and adjusted < alpha,
                **result.record(),
            )
        )
        if numeric:
            test = psi(a, b)
            rows.append(
                dict(
                    section="covariate",
                    metric="psi",
                    feature=k,
                    value=test.statistic,
                    **test.record(),
                )
            )
    return rows


def split_checks(
    reference: pd.DataFrame, current: pd.DataFrame, entity: str | None, temporal: bool
) -> list[dict[str, Any]]:
    if temporal and (
        not reference.index.is_monotonic_increasing
        or not current.index.is_monotonic_increasing
        or reference.index[-1] >= current.index[0]
    ):
        raise ContractError("Reference observations must precede evaluation")
    if entity is not None:
        if (
            entity not in current
            or reference[entity].isna().any()
            or current[entity].isna().any()
            or current[entity].isin(reference[entity]).any()
        ):
            raise ContractError("Entity IDs must be present and disjoint across samples")
    hashes = pd.util.hash_pandas_object(reference, index=False)
    duplicated = pd.util.hash_pandas_object(current, index=False).isin(hashes)
    rows = [
        dict(
            section="quality",
            metric="matching_rows",
            value=int(duplicated.sum()),
            status="warning" if duplicated.any() else "pass",
            reason="Exact feature matches across samples require an identity check",
        )
    ]
    for k in current:
        rows.append(
            dict(
                section="quality",
                metric="missing_rate",
                feature=k,
                value=current[k].isna().mean(),
                reference=reference[k].isna().mean(),
            )
        )
    return rows
