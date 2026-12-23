"""Small, explicitly supervised TabM training loop and TabDPT task adapter."""

from time import perf_counter
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ..core.base import ContractError, require
from ..core.policy import settings


class TabMEstimator:
    """Average member probabilities for classification and values for regression."""

    def __init__(
        self,
        task: str,
        seed: int,
        device: str,
        batch_size: int,
        epochs: int = 20,
        lr: float = 0.002,
        **architecture: Any,
    ):
        if type(epochs) is not int or min(batch_size, epochs, lr) <= 0 or not np.isfinite(lr):
            raise ContractError("Positive epochs, learning rate and batch size required")
        self.classifier = task == "classification"
        self.seed = seed
        self.device = device
        self.batch = batch_size
        self.epochs = epochs
        self.lr = lr
        self.architecture = {"k": 8, "n_blocks": 2, "d_block": 64, "dropout": 0.1} | architecture

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        begun = perf_counter()
        limit = settings().budget.seconds
        tabm = require("tabm", "tabm")
        torch = require("torch", "tabm")
        self.scaler_ = StandardScaler().fit(X)
        x = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        if self.classifier:
            self.classes_, encoded = np.unique(y, return_inverse=True)
            labels = torch.as_tensor(encoded, dtype=torch.long)
        else:
            self.target_ = StandardScaler().fit(y[:, None])
            labels = torch.as_tensor(
                self.target_.transform(y[:, None]).ravel(), dtype=torch.float32
            )
        devices = [torch.cuda.current_device()] if self.device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.seed)
            if devices:
                torch.cuda.manual_seed(self.seed)
            net = tabm.TabM.make(
                n_num_features=X.shape[1],
                d_out=len(self.classes_) if self.classifier else 1,
                **self.architecture,
            ).to(self.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr)
            rng = np.random.default_rng(self.seed)
            for _ in range(self.epochs):
                order = rng.permutation(len(X))
                for start in range(0, len(X), self.batch):
                    if limit is not None and perf_counter() - begun > limit:
                        raise TimeoutError(
                            "TabM exceeded the training budget before the next batch"
                        )
                    idx = order[start : start + self.batch]
                    logits = net(x[idx].to(self.device))
                    truth = labels[idx].to(self.device)[:, None].expand(-1, logits.shape[1])
                    if self.classifier:
                        loss = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), truth.reshape(-1)
                        )
                    else:
                        loss = (logits.squeeze(-1) - truth).square().mean()
                    if not torch.isfinite(loss):
                        raise ContractError(
                            "Non-finite TabM loss. Check input scales and learning rate."
                        )
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            self.network_ = net.eval()
        return self

    def _outputs(self, X: pd.DataFrame) -> np.ndarray:
        torch = require("torch", "tabm")
        x = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        values = []
        with torch.inference_mode():
            for batch in x.split(self.batch):
                out = self.network_(batch.to(self.device))
                if self.classifier:
                    out = out.softmax(-1)
                values.append(out.mean(1).cpu().numpy())
        return np.concatenate(values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._outputs(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = self._outputs(X)
        return (
            self.classes_[out.argmax(1)]
            if self.classifier
            else self.target_.inverse_transform(out).ravel()
        )


class TabDPTAdapter:
    """Preserve label vocabulary and separate model options from inference options."""

    def __init__(
        self,
        task: str,
        seed: int,
        device: str,
        batch_size: int,
        model_path: str,
        n_ensembles: int = 1,
        context_size: int | None = None,
        **options: Any,
    ):
        if n_ensembles < 1 or (context_size is not None and context_size < 1):
            raise ContractError("Positive context size and ensemble size required")
        module = require("tabdpt", "tabdpt")
        self.classifier = task == "classification"
        cls = module.TabDPTClassifier if self.classifier else module.TabDPTRegressor
        self.estimator = cls(
            device=device,
            model_weight_path=model_path,
            **({"compile": False, "use_flash": False, "verbose": False} | options),
        )
        self.inference = dict(
            seed=seed, n_ensembles=n_ensembles, context_size=context_size, batch_size=batch_size
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        if self.classifier:
            self.encoder_ = LabelEncoder().fit(y)
            self.classes_ = self.encoder_.classes_
            y = self.encoder_.transform(y)
        self.estimator.fit(X.to_numpy(dtype=float), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.ensemble_predict_proba(X.to_numpy(dtype=float), **self.inference)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.classifier:
            return self.classes_[self.predict_proba(X).argmax(1)]
        return self.estimator.predict(X.to_numpy(dtype=float), **self.inference)

    def quantiles(self, X: pd.DataFrame, levels: tuple[float, ...]) -> pd.DataFrame:
        if not levels or any(not 0 < q < 1 for q in levels) or sorted(set(levels)) != list(levels):
            raise ContractError("Use increasing, distinct interior probabilities")
        full = self.estimator.predict(X.to_numpy(dtype=float), output_type="full", **self.inference)
        values = require("tabdpt", "tabdpt").distribution_quantiles(full, list(levels))
        return pd.DataFrame(np.column_stack(values), index=X.index, columns=levels)
