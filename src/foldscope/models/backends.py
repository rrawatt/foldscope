from typing import Any

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from ..core.base import ContractError, require
from ..core.config import Budget


def build(name: str, task: str, seed: int, device: str, params: dict[str, Any]) -> Any:
    classifier = task == "classification"
    if task not in ("classification", "regression"):
        raise ContractError(task)
    suffix = "Classifier" if classifier else "Regressor"
    if device != "cpu" and name not in ("tabicl", "tabpfn", "catboost"):
        raise ContractError("This wrapper only supports CPU")
    basic: dict[str, tuple[Any, dict[str, Any]]] = (
        {
            "logistic": (LogisticRegression, dict(max_iter=1500, random_state=seed)),
            "majority": (DummyClassifier, dict(strategy="most_frequent")),
        }
        if classifier
        else {
            "ols": (LinearRegression, {}),
            "mean": (DummyRegressor, dict(strategy="mean")),
            "ridge": (Ridge, {}),
            "gp": (GaussianProcessRegressor, dict(random_state=seed, normalize_y=True)),
        }
    )
    if name in basic:
        cls, defaults = basic[name]
        return cls(**(defaults | params))
    if name == "gam" and not classifier:
        return require("pygam", "gam").LinearGAM(**params)
    if name == "lightgbm" or (name == "quantile" and not classifier):
        options: dict[str, Any] = dict(random_state=seed, n_jobs=1, verbosity=-1)
        if name == "quantile":
            options.update(objective="quantile", alpha=0.5)
        return getattr(require("lightgbm", "trees"), "LGBM" + suffix)(**(options | params))
    if name == "catboost":
        device = Budget(device=device).resolve_device() if device != "cpu" else device
        options = dict(
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
            task_type="GPU" if device == "cuda" else "CPU",
        )
        return getattr(require("catboost", "trees"), "CatBoost" + suffix)(**(options | params))
    if name == "weighted_xgb" and classifier:
        return require("xgboost", "trees").XGBClassifier(
            **(dict(random_state=seed, n_jobs=1) | params)
        )
    if name in ("tabpfn", "tabicl"):
        prefix = "TabPFN" if name == "tabpfn" else "TabICL"
        cls = getattr(require(name, "foundation"), prefix + suffix, None)
        if cls is None:
            raise ContractError(f"Installed {name} does not support {task}")
        options = dict(
            device=Budget(device=device).resolve_device(),
            random_state=seed,
            n_estimators=1,
        )
        if name == "tabpfn":
            options.update(fit_mode="low_memory", auto_scale_n_estimators=False)
        return cls(**(options | params))
    raise ContractError(f"{name} unavailable for {task}")
