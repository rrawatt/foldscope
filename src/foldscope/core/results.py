from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from .base import ContractError


@dataclass(frozen=True)
class TestResult:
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

    def record(self) -> dict[str, Any]:
        return dict(**asdict(self), reject=self.reject)


@dataclass
class Report:
    rows: list[dict[str, Any]]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def to_json(self) -> str:
        return self.to_frame().to_json(orient="records", double_precision=15)

    def to_csv(self) -> str:
        return self.to_frame().to_csv(index=False)


@dataclass
class Explanation:
    method: str
    values: pd.DataFrame
    baseline: Any = None
