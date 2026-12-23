"""Factories are fresh for each caller. Optional libraries load only at use."""

from collections.abc import Callable
from functools import partial
from typing import Any

from .core.references import technical_notes
from .core.registry import Capability, Registry
from .explainability import (
    ale,
    counterfactuals,
    integrated_gradients,
    permutation,
    shap_values,
    surrogate,
)
from .features import Projection, Selector
from .features.extraction import relational, time_features
from .finance.risk import Volatility
from .models import CoxPH, DensityClusters, Model
from .models.causal import double_ml
from .models.generative import TabDDPM
from .models.recommendation import LightGCN
from .monitoring import categorical, ks, psi, shift
from .monitoring.outcomes import instability, labeled_windows
from .monitoring.streams import LossMonitor
from .optimisation.automl import AutoML
from .preprocessing.anomaly import Detector, stl_mad
from .preprocessing.categories import OrderedEncoder
from .preprocessing.forest import MissForest
from .preprocessing.numeric import ChainedImputer, MedianImputer, NumericTransform
from .timeseries import Forecast
from .timeseries.bvar import BayesianVAR
from .uncertainty import AdaptiveConformal, Calibration, Conformal
from .uncertainty.ensemble import DeepEnsemble


def default_registry() -> Registry:
    r = Registry()

    def add(
        name: str,
        tasks: str,
        factory: Callable[..., Any],
        dep: str = "scikit-learn",
        **metadata: Any,
    ) -> None:
        r.register(
            Capability(
                name,
                tuple(tasks.split()),
                tuple(dep.split()),
                **technical_notes(name, dep),
                **metadata,
            ),
            factory,
        )

    for method in ("mad", "isolation", "lof"):
        add(
            method,
            "anomaly",
            partial(Detector, method=method),
            limits="Complete data, LOF requires more rows than neighbors",
        )
    add(
        "median",
        "imputation",
        MedianImputer,
        missing=True,
        inputs="Numeric, at least one observation per feature",
    )
    add(
        "mice",
        "imputation",
        ChainedImputer,
        missing=True,
        inputs="Numeric, >=2 observed columns",
        limits="Experimental sklearn iterative imputation, separate posterior draws",
    )
    add(
        "missforest",
        "imputation",
        MissForest,
        categorical=True,
        missing=True,
        inputs="Mixed frame, >=2 observed columns",
        limits="Stores training sweeps. Avoid high cardinality.",
    )
    add(
        "ordered",
        "encoding",
        OrderedEncoder,
        categorical=True,
        inputs="Named categories, numeric target, ordered rows",
    )
    for method in ("robust", "yeo_johnson"):
        add(method, "scaling", partial(NumericTransform, method=method))
    for method in ("elastic_net", "mutual_info", "boruta"):
        add(
            method,
            "selection",
            partial(Selector, method=method),
            "Boruta scikit-learn" if method == "boruta" else "scikit-learn",
            inputs="Numeric DataFrame + target",
        )
    for method in ("pca", "autoencoder", "umap"):
        add(
            method,
            "projection anomaly" if method == "autoencoder" else "projection",
            partial(Projection, method=method),
            "umap-learn" if method == "umap" else "scikit-learn",
        )
    for task, methods in [
        (
            "classification",
            "logistic majority weighted_xgb lightgbm catboost tabicl tabdpt tabm",
        ),
        (
            "regression",
            "ols mean ridge gam gp quantile lightgbm catboost tabicl tabdpt tabm",
        ),
    ]:
        for method in methods.split():
            name = (
                f"{method}_{task}"
                if method in ("lightgbm", "catboost", "tabicl", "tabdpt", "tabm")
                else method
            )
            dep = {
                "gam": "pygam",
                "weighted_xgb": "xgboost",
                "quantile": "lightgbm",
            }.get(method, method if name != method else "scikit-learn")
            limits = {
                "gp": "Cubic fit time in row count",
                "tabm": "Local training, dense numeric inputs. Cost scales with ensemble width.",
                "tabdpt": "Local reviewed weights, CPU or CUDA. Check retrieval context and memory.",
                "tabicl": "Pretraining 300–48k rows, 2–100 columns, device memory dependent",
                "weighted_xgb": "Classes 0..K-1",
            }.get(method, "In memory, backend limits apply")
            add(
                name,
                task,
                partial(Model, algorithm=method, task=task),
                dep,
                probabilities=task == "classification",
                gpu=method in ("catboost", "tabicl", "tabdpt", "tabm"),
                missing=method in ("weighted_xgb", "lightgbm", "catboost", "quantile"),
                categorical=method == "catboost",
                inputs="Numeric features + labels, CatBoost also accepts non-null strings",
                limits=limits,
                backend_notes="See docs/backends.md for inspected versions and constraints",
            )
    add(
        "cox",
        "survival",
        CoxPH,
        "lifelines",
        inputs="Numeric X, positive durations, 0/1 events",
    )
    add("hdbscan", "clustering", DensityClusters, limits="Transductive")
    add(
        "lightgcn",
        "recommendation",
        LightGCN,
        "torch",
        gpu=True,
        inputs="user and item columns, implicit positive events",
        limits="Full graph propagation, warm users only",
    )
    for method, dep in [
        ("lightgbm", "lightgbm"),
        ("autoarima", "pmdarima"),
        ("chronos", "chronos-forecasting torch"),
    ]:
        add(
            method + "_forecast",
            "forecasting",
            partial(Forecast, method=method),
            dep,
            gpu=method == "chronos",
            inputs="Ordered DataFrame" if method == "lightgbm" else "Ordered Series",
            limits="Direct fit per lead for LightGBM, checkpoint-specific context for Chronos",
        )
    add(
        "bvar",
        "forecasting",
        BayesianVAR,
        "scipy",
        inputs="Ordered multivariate numeric frame",
    )
    add("gjr", "volatility", Volatility, "arch", inputs="Ordered decimal returns")
    for method in ("platt", "isotonic", "temperature"):
        add(
            method,
            "calibration",
            partial(Calibration, method=method),
            probabilities=True,
            inputs="Fitted binary classifier and independent holdout",
        )
    add(
        "conformal",
        "interval",
        Conformal,
        "numpy",
        inputs="Fitted regressor and independent holdout",
    )
    add(
        "adaptive",
        "interval",
        AdaptiveConformal,
        "numpy",
        inputs="Absolute scores, sequential outcomes",
    )
    add("ensemble", "uncertainty", DeepEnsemble)
    add(
        "loss",
        "monitoring",
        LossMonitor,
        "numpy",
        inputs="Bounded labeled loss stream",
        backend_notes="ADWIN needs river",
    )
    # Functional workflows instantiate configured callables without capturing datasets.
    workflows: list[tuple[str, str, Callable[..., Any], str, str]] = [
        (
            "outcomes",
            "monitoring",
            labeled_windows,
            "scipy scikit-learn",
            "Two windows with labels and probabilities",
        ),
        ("instability", "monitoring", instability, "numpy", "Fitted models and common probe"),
        ("ks", "monitoring", ks, "scipy", "Two finite vectors"),
        ("chi_square", "monitoring", categorical, "scipy", "Two categorical samples"),
        ("psi", "monitoring", psi, "numpy", "Two finite vectors"),
        ("shift", "monitoring", shift, "scipy scikit-learn", "Two numeric frames"),
        (
            "double_ml",
            "causal",
            double_ml,
            "doubleml",
            "Controls, treatment and outcome",
        ),
        ("stl", "anomaly", stl_mad, "statsmodels", "Retrospective series and period"),
        (
            "featuretools",
            "extraction",
            relational,
            "featuretools",
            "Static parent and timestamped child",
        ),
        ("tsfresh", "extraction", time_features, "tsfresh", "Long panel with cutoff"),
        (
            "permutation",
            "importance explainability",
            permutation,
            "scikit-learn",
            "Model and labeled test frame",
        ),
        ("ale", "explainability", ale, "numpy", "Model, numeric frame and feature"),
        (
            "shap",
            "explainability",
            shap_values,
            "shap",
            "Model, frame and optional background",
        ),
        (
            "ig",
            "explainability",
            integrated_gradients,
            "torch",
            "Scalar PyTorch network and numeric frame",
        ),
        (
            "ebm",
            "explainability",
            surrogate,
            "interpret-core",
            "Model and numeric frame",
        ),
        (
            "dice",
            "explainability",
            counterfactuals,
            "dice-ml",
            "0/1 classifier and one numeric query",
        ),
    ]
    for name, task, fn, dep, inputs in workflows:
        add(
            name,
            task,
            partial(partial, fn),
            dep,
            inputs=inputs,
            categorical=name == "chi_square",
            gpu=name == "ig",
        )
    add(
        "tabddpm",
        "generation",
        TabDDPM,
        "torch",
        gpu=True,
        limits="Continuous only, no privacy guarantee",
    )
    add(
        "autogluon",
        "automl",
        AutoML,
        "autogluon.tabular lightgbm",
        missing=True,
        categorical=True,
        inputs="DataFrame, labels, writable directory",
        limits="IID only, disk-backed",
    )
    return r
