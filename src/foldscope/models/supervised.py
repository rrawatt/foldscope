from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils.class_weight import compute_sample_weight

from ..checkpoints import Checkpoints
from ..core.base import Component, ContractError, require
from ..core.config import Budget
from ..core.data import Schema, frame, target
from ..core.policy import configure, controls, experimental, settings
from ..core.probability import probability_matrix
from ..core.resources import execution, preflight
from .backends import build
from .precision import check_xgb_features


class Model(Component):
    """Single-output supervised model. Pass backend hyperparameters in options."""

    def __init__(
        self,
        algorithm: str = "logistic",
        task: str = "classification",
        options: dict[str, Any] | None = None,
        seed: int | None = None,
        device: str | None = None,
        class_weight: dict[Any, float] | str | None = None,
        budget: Budget | None = None,
    ):
        self.algorithm = algorithm
        self.task = task
        self.options = options
        self.seed = seed
        self.device = device
        self.class_weight = class_weight
        self.budget = budget

    def _data(self, X: pd.DataFrame) -> pd.DataFrame:
        return frame(
            X,
            numeric=self.algorithm != "catboost",
            missing=self.algorithm in {"catboost", "weighted_xgb", "lightgbm", "quantile"},
        )

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._reset()
        schema = Schema.infer(self._data(X))
        labels = target(X, y)
        if self.task == "classification" and len(np.unique(labels)) < 2:
            raise ContractError("Need at least two classes")
        with configure(budget=self.budget or settings().budget), controls():
            return self._fit(X, labels, schema)

    def _fit(self, X: pd.DataFrame, labels: np.ndarray, schema: Schema) -> Self:
        b = settings().budget
        options = dict(self.options or {})
        key = self.algorithm
        neural = key in {"tabicl", "tabdpt", "tabm"}
        checkpoint = None
        if neural:
            experimental(key)
            if set(options) & {
                "device",
                "allow_auto_download",
                "model_weight_path",
                "checkpoint_version",
                "random_state",
                "seed",
            }:
                raise ContractError(
                    "Set device/seed directly and supply verified weights via model_path"
                )
            options.setdefault("batch_size", b.batch_size)
            if (
                not isinstance(options["batch_size"], int)
                or not 0 < options["batch_size"] <= b.batch_size
            ):
                raise ContractError("Use a positive batch_size within the declared budget")
            if key != "tabm":
                kind = "tabicl_" + self.task if key == "tabicl" else key
                cache = Checkpoints()
                checkpoint = cache.describe(kind)
                require(key, "foundation" if key == "tabicl" else key)
                options["model_path"] = str(cache.verify(kind, options.get("model_path")))
        plan = preflight(
            int(X.memory_usage(deep=True).sum()),
            checkpoint_bytes=checkpoint["bytes"] if checkpoint else 0,
            device=self.device or b.device,
        )
        device = plan["device"]
        if key in {"weighted_xgb", "lightgbm", "quantile"}:
            options.setdefault("n_jobs", b.jobs)
        elif key == "catboost":
            options.setdefault("thread_count", b.jobs)
        if key in {"lightgbm", "quantile", "weighted_xgb", "catboost"} and set(options) & {
            "device",
            "device_type",
            "task_type",
            "gpu_id",
        }:
            raise ContractError("Use the Foldscope device setting, not backend device overrides")
        if self.algorithm == "weighted_xgb" and not np.array_equal(
            np.unique(labels), np.arange(len(np.unique(labels)))
        ):
            raise ContractError("Weighted XGBoost needs class labels 0 to K-1")
        if self.algorithm == "catboost":
            options.setdefault(
                "cat_features",
                list(X.select_dtypes(exclude=["number", "bool"]).columns),
            )
        weight = self.class_weight
        if self.algorithm == "weighted_xgb" and weight is None:
            weight = "balanced"
        kwargs = {}
        if weight is not None:
            if self.task != "classification" or neural:
                raise ContractError("Weighting not supported")
            kwargs["sample_weight"] = compute_sample_weight(weight, labels)
        if any(
            k in options and not 1 <= options[k] <= b.jobs
            for k in ("n_jobs", "thread_count", "num_threads")
        ):
            raise ContractError("Requested worker count exceeds the configured job budget")
        with execution(plan):
            model = build(
                key, self.task, b.seed if self.seed is None else self.seed, device, options
            )
            if key == "weighted_xgb":
                check_xgb_features(X, training=True)
            model.fit(X, labels, **kwargs)
        self.resources_ = plan
        self.checkpoint_ = {**checkpoint, "path": options["model_path"]} if checkpoint else None
        self.resolved_seed_ = b.seed if self.seed is None else self.seed
        self.backend_ = model
        self.schema_ = schema
        self.training_index_ = X.index.copy()
        if self.task == "classification":
            self.classes_ = np.asarray(model.classes_)
        self.ready_ = True
        return self

    def _validate(self, X: pd.DataFrame) -> None:
        self._check()
        self.schema_.validate(self._data(X))
        if self.algorithm == "weighted_xgb":
            check_xgb_features(X, training=False)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._validate(X)
        with controls(), execution(self._inference_plan(X)):
            return np.asarray(self.backend_.predict(X)).reshape(len(X))

    def _inference_plan(self, X: pd.DataFrame) -> dict[str, Any]:
        return preflight(
            int(X.memory_usage(deep=True).sum()),
            device=self.resources_["device"],
            budget=self.budget or settings().budget,
        )

    def predict_quantiles(
        self, X: pd.DataFrame, levels: tuple[float, ...] = (0.1, 0.5, 0.9)
    ) -> pd.DataFrame:
        """TabDPT predictive quantiles. No conformal coverage guarantee."""
        self._validate(X)
        if self.algorithm != "tabdpt" or self.task != "regression":
            raise ContractError("TabDPT regressor required")
        with controls(), execution(self._inference_plan(X)):
            return self.backend_.quantiles(X, levels)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._validate(X)
        if self.task != "classification":
            raise ContractError("Classification required")
        with controls(), execution(self._inference_plan(X)):
            raw = self.backend_.predict_proba(X)
        if self.algorithm in {"weighted_xgb", "tabm", "tabdpt", "tabicl"}:
            return probability_matrix(raw, len(X), len(self.classes_))
        return np.asarray(raw)

    def score(self, X: pd.DataFrame, y: Any) -> float:
        metric = accuracy_score if self.task == "classification" else r2_score
        return float(metric(target(X, y), self.predict(X)))

    def interactions(self) -> pd.DataFrame:
        self._check()
        if self.algorithm != "catboost":
            raise ContractError("CatBoost required")
        names = self.schema_.names
        return pd.DataFrame(
            [
                (names[int(a)], names[int(b)], v)
                for a, b, v in self.backend_.get_feature_importance(type="Interaction")
            ],
            columns=["first", "second", "strength"],
        )

    def posterior(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        if self.algorithm != "gp":
            raise ContractError("Gaussian process required")
        mean, std = self.backend_.predict(X, return_std=True)
        return pd.DataFrame(dict(mean=mean, std=std), index=X.index)
