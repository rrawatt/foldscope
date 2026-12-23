import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import ContractError


class TabularResult(ABC):
    """Render results without importing any plotting library until explicitly requested."""

    @abstractmethod
    def to_frame(self) -> pd.DataFrame: ...

    def to_dict(self) -> list[dict[str, Any]]:
        return json.loads(self.to_json())

    def to_json(self) -> str:
        return self.to_frame().to_json(orient="records", double_precision=15)

    def to_csv(self) -> str:
        return self.to_frame().to_csv(index=False)

    def describe(self) -> pd.DataFrame:
        return self.to_frame().describe(include="all")

    def summary(self) -> pd.DataFrame:
        df = self.to_frame()
        keys = [k for k in ("section", "status") if k in df]
        return (
            df.groupby(keys, dropna=False).size().reset_index(name="count") if keys else df.head(10)
        )

    def _repr_html_(self) -> str:
        return self.to_frame().to_html(index=False, escape=True, max_rows=30)

    def plot(self, x: str = "metric", y: str = "value", kind: str = "barh", **filters: Any) -> Any:
        from ..reporting import chart

        return chart(self.to_frame(), x, y, kind, filters)

    def compare(
        self,
        other: "TabularResult",
        keys: tuple[str, ...] = ("section", "metric"),
        metric: str = "value",
    ) -> pd.DataFrame:
        left, right = self.to_frame(), other.to_frame()
        if not keys or type(self) is not type(other):
            raise ContractError("Use matching result types and explicit keys")
        for df in (left, right):
            if not set((*keys, metric)) <= set(df) or df.duplicated(list(keys)).any():
                raise ContractError("Use unique pairing keys and an existing metric")
        if ("task" in left) != ("task" in right) or (
            "task" in left and (left.task.nunique() != 1 or set(left.task) != set(right.task))
        ):
            raise ContractError("Incompatible tasks")
        if any(not pd.api.types.is_numeric_dtype(d[metric]) for d in (left, right)):
            raise ContractError("Use numeric measures for comparison")
        a, b = [d.set_index(list(keys))[metric] for d in (left, right)]
        if not a.index.sort_values().equals(b.index.sort_values()):
            raise ContractError("Pairing keys differ")
        return pd.DataFrame({"left": a, "right": b, "difference": a - b})

    def report(
        self, path: str | Path, title: str = "Foldscope review", *, figure: Any = None
    ) -> Path:
        from ..reporting import render

        return render(self, path, title, figure)


@dataclass(frozen=True)
class TestResult(TabularResult):
    method: str
    statistic: float
    p_value: float | None
    assumptions: str
    effect: float | None = None
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if (
            not 0 < self.alpha < 1
            or not np.isfinite(self.statistic)
            or (self.p_value is not None and not 0 <= self.p_value <= 1)
        ):
            raise ContractError("Undefined test or invalid significance level")

    @property
    def reject(self) -> bool | None:
        return None if self.p_value is None else bool(self.p_value < self.alpha)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.record()])

    def record(self) -> dict[str, Any]:
        return dict(**asdict(self), reject=self.reject)


@dataclass
class Report(TabularResult):
    rows: list[dict[str, Any]]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def select(self, **filters: Any) -> "Report":
        df = self.to_frame()
        for key, value in filters.items():
            df = df.loc[df[key] == value]
        return Report(df.to_dict(orient="records"))


@dataclass
class Explanation(TabularResult):
    method: str
    values: pd.DataFrame
    baseline: Any = None

    def to_frame(self) -> pd.DataFrame:
        return self.values.rename_axis("feature_or_row").reset_index()
