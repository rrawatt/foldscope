"""Diagnostics on labeled windows and on a fixed probe population."""

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import ContractError
from ..core.results import Report
from ..evaluation import classification
from . import categorical, vector


def labeled_windows(
    reference_y: Any,
    reference_probability: Any,
    current_y: Any,
    current_probability: Any,
    alpha: float = 0.05,
    bins: int = 10,
) -> Report:
    """Separate marginal outcome changes, proper losses and calibration diagnostics."""
    ref, new = vector(reference_y), vector(current_y)
    if not all(np.isin(v, [0, 1]).all() for v in (ref, new)):
        raise ContractError("Binary 0/1 outcomes required")
    prevalence = categorical(ref, new, alpha)
    rows = [
        dict(
            section="label_marginal",
            metric="prevalence",
            reference=ref.mean(),
            current=new.mean(),
            **prevalence.record(),
        )
    ]
    a, b = [
        classification(y, (p >= 0.5).astype(int), p, classes=[0, 1], bins=bins)
        for y, p in ((ref, vector(reference_probability)), (new, vector(current_probability)))
    ]
    for metric in ("log_loss", "brier", "roc_auc", "ece"):
        rows.append(
            dict(
                section="calibration" if metric == "ece" else "performance",
                metric=metric,
                reference=a[metric],
                current=b[metric],
                change=b[metric] - a[metric],
            )
        )
    return Report(rows)


def instability(models: list[Any], probe: pd.DataFrame) -> pd.DataFrame:
    """Prediction dispersion across separately fitted models on identical rows."""
    if len(models) < 2 or len({m.task for m in models}) != 1:
        raise ContractError("Need several fits for the same task")
    if models[0].task == "classification":
        if len(models[0].classes_) != 2 or not all(
            np.array_equal(models[0].classes_, m.classes_) for m in models
        ):
            raise ContractError("Require matching binary label spaces")
        predictions = np.stack([m.predict_proba(probe)[:, 1] for m in models])
    else:
        predictions = np.stack([m.predict(probe) for m in models])
    return pd.DataFrame(
        dict(
            mean=predictions.mean(0),
            std=predictions.std(0, ddof=1),
            spread=np.ptp(predictions, axis=0),
        ),
        index=probe.index,
    )
