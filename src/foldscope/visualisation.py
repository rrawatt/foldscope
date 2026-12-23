"""Holdout diagnostics for a frozen classifier or regressor. Plotting imports stay lazy."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.calibration import CalibrationDisplay

from .core.base import ContractError, require
from .core.data import target
from .uncertainty import check_holdout


def diagnostic_plot(model: Any, X: pd.DataFrame, y: Any, *, bins: int = 10) -> Any:
    """Return a matplotlib Figure without showing, saving or refitting anything."""
    check_holdout(model, X, model.task)
    labels = target(X, y)
    if model.task not in {"classification", "regression"} or bins < 2:
        raise ContractError("Choose a binary classifier or regressor, and at least two bins")
    if model.task == "classification" and (
        len(model.classes_) != 2 or not np.array_equal(np.unique(labels), model.classes_)
    ):
        raise ContractError("Provide both known binary classes")
    plt = require("matplotlib.pyplot", "reporting")
    pred = model.predict(X)
    accent = "#116b69"
    if model.task == "classification":
        prob = model.predict_proba(X)[:, 1]
        truth = labels == model.classes_[1]
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
        roc, pr, cal, cm = axes.ravel()
        metrics.RocCurveDisplay.from_predictions(
            truth, prob, ax=roc, curve_kwargs={"color": accent}
        )
        roc.plot([0, 1], [0, 1], "--", color="grey")
        metrics.PrecisionRecallDisplay.from_predictions(truth, prob, ax=pr)
        pr.axhline(truth.mean(), color="grey", ls="--")
        CalibrationDisplay.from_predictions(truth, prob, n_bins=bins, ax=cal, color=accent)
        metrics.ConfusionMatrixDisplay.from_predictions(
            labels, pred, ax=cm, colorbar=False, cmap="GnBu"
        )
        for ax, title in zip(
            axes.ravel(),
            ("ROC", "Precision and recall", "Reliability", "Classification counts"),
            strict=True,
        ):
            ax.set_title(title, loc="left")
    else:
        fig, (actual, residual) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        actual.scatter(labels, pred, color=accent, alpha=0.65)
        limits = [min(pred.min(), labels.min()), max(pred.max(), labels.max())]
        actual.plot(limits, limits, "--", color="grey")
        actual.set(xlabel="Observed", ylabel="Predicted")
        residual.scatter(pred, labels - pred, color=accent, alpha=0.65)
        residual.axhline(0, color="grey", ls="--")
        residual.set(xlabel="Predicted", ylabel="Observed minus predicted")
    return fig
