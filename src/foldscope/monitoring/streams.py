import numpy as np

from ..core.base import ContractError, require


class LossMonitor:
    """One-sided CUSUM and optional ADWIN on delayed, bounded prequential losses."""

    def __init__(
        self,
        baseline: float,
        threshold: float = 5,
        allowance: float = 0.01,
        delta: float | None = None,
    ):
        if (
            not 0 <= baseline <= 1
            or threshold <= 0
            or allowance < 0
            or (delta is not None and not 0 < delta < 1)
        ):
            raise ContractError("Invalid stream settings")
        self.baseline = baseline
        self.threshold = threshold
        self.allowance = allowance
        self.total = 0.0
        self.detector = (
            None if delta is None else require("river.drift", "monitoring").ADWIN(delta=delta)
        )

    def monitor(self, loss: float) -> dict[str, float | bool | None]:
        if not np.isfinite(loss) or not 0 <= loss <= 1:
            raise ContractError("Provide observed loss in [0,1]")
        self.total = max(0.0, self.total + loss - self.baseline - self.allowance)
        alarm = self.total >= self.threshold
        result = dict(cusum=self.total, degradation=alarm)
        if alarm:
            self.total = 0.0
        if self.detector is not None:
            self.detector.update(loss)
        return {
            **result,
            "adwin": None if self.detector is None else bool(self.detector.drift_detected),
        }
