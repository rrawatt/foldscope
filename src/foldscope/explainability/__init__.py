from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from ..core.base import ContractError, require
from ..core.data import frame, target
from ..core.results import Explanation


def permutation(
    model: Any, X: pd.DataFrame, y: Any, repeats: int = 10, seed: int = 42
) -> Explanation:
    out = permutation_importance(model, X, target(X, y), n_repeats=repeats, random_state=seed)
    return Explanation(
        "permutation",
        pd.DataFrame(dict(mean=out.importances_mean, std=out.importances_std), index=X.columns),
    )


def _response(model: Any, X: pd.DataFrame) -> np.ndarray:
    if model.task == "regression":
        return model.predict(X)
    if len(model.classes_) != 2:
        raise ContractError("Binary classification required")
    return model.predict_proba(X)[:, 1]


def ale(model: Any, X: pd.DataFrame, feature: str, bins: int = 10) -> Explanation:
    """First-order ALE centered by empirical bin frequencies."""
    x = frame(X, numeric=True)[feature].to_numpy()
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        raise ContractError("Constant feature")
    ids = np.searchsorted(edges[1:-1], x, side="left")
    delta = _response(model, X.assign(**{feature: edges[ids + 1]})) - _response(
        model, X.assign(**{feature: edges[ids]})
    )
    counts = np.bincount(ids, minlength=len(edges) - 1)
    if (counts == 0).any():
        raise ContractError("Empty ALE bin. Reduce bins.")
    changes = np.bincount(ids, weights=delta) / counts
    effects = np.cumsum(changes) - changes / 2
    return Explanation(
        "ALE",
        pd.DataFrame(
            {
                feature: (edges[1:] + edges[:-1]) / 2,
                "effect": effects - np.average(effects, weights=counts),
                "count": counts,
            }
        ),
    )


def shap_values(
    model: Any,
    X: pd.DataFrame,
    background: pd.DataFrame | None = None,
    samples: int = 200,
    output: int = 1,
) -> Explanation:
    """Without background use TreeSHAP on a fitted Model. Otherwise explain scalar response with KernelSHAP."""
    shap = require("shap", "explainability")
    if background is None:
        model._validate(X)
        out = shap.TreeExplainer(model.backend_)(X)
        values, base = out.values, out.base_values
        if values.ndim == 3:
            values, base = values[:, :, output], base[:, output]
        return Explanation("TreeSHAP", pd.DataFrame(values, index=X.index, columns=X.columns), base)
    if not X.columns.equals(background.columns):
        raise ContractError("Background schema differs")
    explainer = shap.KernelExplainer(
        lambda a: _response(model, pd.DataFrame(a, columns=X.columns)), background
    )
    return Explanation(
        "KernelSHAP",
        pd.DataFrame(
            explainer.shap_values(X, nsamples=samples, silent=True),
            index=X.index,
            columns=X.columns,
        ),
        explainer.expected_value,
    )


def integrated_gradients(
    network: Any, X: pd.DataFrame, baseline: Any = None, steps: int = 64
) -> Explanation:
    """Scalar, batch-independent PyTorch output. Caller supplies network in evaluation mode."""
    torch = require("torch", "deep-learning")
    if network.training or steps < 1:
        raise ContractError("Use eval mode and positive steps")
    param = next(network.parameters())
    x = torch.as_tensor(frame(X, numeric=True).to_numpy(), dtype=param.dtype, device=param.device)
    b = (
        torch.zeros_like(x)
        if baseline is None
        else torch.as_tensor(baseline, dtype=x.dtype, device=x.device).expand_as(x)
    )
    total = torch.zeros_like(x)
    for i in range(steps):
        point = (b + (x - b) * (i + 0.5) / steps).detach().requires_grad_()
        output = network(point)
        if output.numel() != len(X):
            raise ContractError("Select one scalar output per row")
        total += torch.autograd.grad(output.sum(), point)[0]
    values = ((x - b) * total / steps).detach().cpu().numpy()
    return Explanation(
        "integrated gradients",
        pd.DataFrame(values, index=X.index, columns=X.columns),
        network(b).detach().cpu().numpy(),
    )


def surrogate(model: Any, X: pd.DataFrame, seed: int = 42, rounds: int = 1000) -> Explanation:
    """EBM regression surrogate of the fitted response or binary probability."""
    ebm = (
        require("interpret.glassbox", "explainability")
        .ExplainableBoostingRegressor(
            random_state=seed, n_jobs=1, max_rounds=rounds, outer_bags=4, interactions=0
        )
        .fit(X, _response(model, X))
    )
    return Explanation(
        "EBM surrogate",
        pd.DataFrame({"importance": ebm.term_importances()}, index=ebm.term_names_),
        ebm.intercept_,
    )


def counterfactuals(
    model: Any,
    reference: pd.DataFrame,
    y: Any,
    query: pd.DataFrame,
    count: int = 2,
    seed: int = 42,
) -> Explanation:
    """DiCE random search for one numeric binary classification query."""
    import random

    dice = require("dice_ml", "counterfactual")
    if len(query) != 1 or not np.array_equal(model.classes_, [0, 1]) or "_label" in reference:
        raise ContractError("One query and 0/1 labels required")
    data = dice.Data(
        dataframe=frame(reference, numeric=True).assign(_label=target(reference, y)),
        continuous_features=list(reference),
        outcome_name="_label",
    )
    engine = dice.Dice(data, dice.Model(model=model, backend="sklearn"), method="random")
    # DiCE seeds process-global RNGs. Restore both on error as well as success.
    state, py_state = np.random.get_state(), random.getstate()
    try:
        result = engine.generate_counterfactuals(
            query, total_CFs=count, desired_class="opposite", random_seed=seed
        )
        table = result.cf_examples_list[0].final_cfs_df
        if table is None or table.empty:
            raise ContractError("No counterfactual found")
        return Explanation("DiCE", table)
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
