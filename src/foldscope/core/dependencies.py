"""Lazy imports and explicit, read-only checks for optional backends."""

import importlib
import sys
from types import MappingProxyType
from typing import Any

# Import paths include the submodule each workflow actually uses. No backend
# is imported until a workflow or an explicit check requests it.
_EXTRAS = MappingProxyType(
    {
        "deep-learning": ("torch",),
        "timeseries": (
            "statsmodels.tsa.seasonal",
            "pmdarima",
            "lightgbm",
            "hmmlearn.hmm",
            "ruptures",
        ),
        "trees": ("lightgbm", "catboost", "xgboost"),
        "features": ("boruta", "umap"),
        "extraction": ("featuretools", "tsfresh"),
        "foundation": ("tabicl",),
        "tabdpt": ("tabdpt",),
        "tabm": ("tabm",),
        "reporting": ("matplotlib", "reportlab"),
        "chronos": ("chronos", "torch"),
        "finance": ("arch",),
        "gam": ("pygam",),
        "causal": ("doubleml",),
        "survival": ("lifelines",),
        "optimisation": ("optuna",),
        "explainability": ("shap", "interpret.glassbox"),
        "counterfactual": ("dice_ml",),
        "monitoring": ("river.drift",),
        "validation": ("SALib.sample.sobol", "SALib.analyze.sobol"),
        "automl": ("autogluon.tabular", "lightgbm"),
    }
)
_PACKAGES = MappingProxyType(
    {
        "autogluon": "autogluon.tabular",
        "boruta": "Boruta",
        "chronos": "chronos-forecasting",
        "dice_ml": "dice-ml",
        "interpret": "interpret-core",
        "umap": "umap-learn",
    }
)
_FEATURES = MappingProxyType(
    {
        "hmmlearn": "Gaussian HMM regime detection",
        "ruptures": "PELT structural break detection",
        "pmdarima": "AutoARIMA forecasting",
        "torch": "PyTorch deep learning",
        "xgboost": "weighted XGBoost classification",
        "statsmodels": "STL decomposition",
        "river": "ADWIN monitoring",
    }
)


class DependencyError(ImportError):
    """An optional backend is missing or could not be loaded."""

    def __init__(
        self,
        message: str,
        *,
        module: str | None = None,
        package: str | None = None,
        extra: str | None = None,
    ) -> None:
        super().__init__(message, name=module)
        self.package = package
        self.extra = extra


def _guidance(root: str, extra: str) -> str:
    if sys.version_info[:2] >= (3, 14) and root in {"hmmlearn", "ruptures", "autogluon"}:
        return (
            f"Foldscope does not support this backend on Python {sys.version_info[0]}.{sys.version_info[1]}. "
            "Create a Python 3.12 or 3.13 environment, then run from the Foldscope project root:\n"
            f'python -m pip install ".[{extra}]"'
        )
    hint = (
        f'From the Foldscope project root run:\npython -m pip install ".[{extra}]"'
        f'\nFor a published Foldscope installation use: python -m pip install "foldscope[{extra}]"'
    )
    if root == "tabdpt":
        hint += "\nUse a separate environment if your Transformers stack requires huggingface-hub 2 or newer."
    if root == "torch":
        hint += "\nFor CPU or CUDA wheels, select the matching build at https://pytorch.org/get-started/locally/."
    return hint


def require(module: str, extra: str) -> Any:
    """Import an optional backend without installing anything or changing algorithms."""
    try:
        return importlib.import_module(module)
    except (ImportError, OSError) as exc:
        root = module.partition(".")[0]
        package = _PACKAGES.get(root, root)
        feature = _FEATURES.get(root, extra.replace("-", " "))
        missing = isinstance(exc, ModuleNotFoundError) and exc.name in (root, module)
        if missing:
            reason = f"Missing optional dependency '{package}' for {feature}."
        else:
            reason = (
                f"Could not load '{package}' for {feature}. {exc}\n"
                "Check native libraries and run python -m pip check."
            )
        error = DependencyError(
            f"{reason}\n{_guidance(root, extra)}", module=module, package=package, extra=extra
        )
        if missing:
            raise error from None
        raise error from exc


def check_dependencies(extra: str) -> dict[str, str]:
    """Check imports for one extra. Return problems by module, or {} when all load."""
    if extra not in _EXTRAS:
        raise ValueError(
            f"Unknown runtime extra {extra!r}. Choose from {', '.join(sorted(_EXTRAS))}."
        )
    problems = {}
    for module in _EXTRAS[extra]:
        try:
            require(module, extra)
        except DependencyError as exc:
            problems[module] = str(exc)
    return problems
