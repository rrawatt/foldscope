"""Continuous, unconditional TabDDPM. Gaussian diffusion with a cosine schedule."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from ..core.base import Component, ContractError, require
from ..core.config import Budget
from ..core.data import frame


class TabDDPM(Component):
    """No categorical diffusion or differential privacy. Numerical columns only."""

    def __init__(
        self,
        steps: int = 100,
        epochs: int = 100,
        width: int = 128,
        lr: float = 0.001,
        budget: Budget = Budget(),
    ):
        self.steps = steps
        self.epochs = epochs
        self.width = width
        self.lr = lr
        self.budget = budget

    def _time(self, t: Any) -> Any:
        torch = require("torch", "deep-learning")
        angle = t[:, None] * self.frequencies_
        return torch.cat([angle.sin(), angle.cos()], dim=1)

    def fit(self, X: pd.DataFrame) -> Self:
        self._reset()
        frame(X, numeric=True)
        if self.steps < 10 or min(self.epochs, self.width, self.lr) <= 0 or (X.nunique() < 2).any():
            raise ContractError(
                "Need variable columns, >=10 diffusion steps and positive training parameters"
            )
        torch = require("torch", "deep-learning")
        self.device_ = device = self.budget.resolve_device()
        self.columns_ = X.columns
        n, d = X.shape
        self.budget.check_bytes(n * d * 32 + (self.width + d + 32) ** 2 * 32)
        self.normalizer_ = QuantileTransformer(
            n_quantiles=min(1000, n), output_distribution="normal", random_state=self.budget.seed
        )
        x = torch.tensor(
            self.normalizer_.fit_transform(X.to_numpy()), device=device, dtype=torch.float32
        )
        grid = np.linspace(0, 1, self.steps + 1)
        curve = np.cos((grid + 0.008) / 1.008 * np.pi / 2) ** 2
        self.alpha_ = torch.tensor(
            np.clip(curve[1:] / curve[:-1], 0.001, 1), device=device, dtype=x.dtype
        )
        self.cumulative_ = self.alpha_.cumprod(0)
        self.frequencies_ = torch.exp(torch.linspace(0, -np.log(10000), 16, device=device))
        nn = torch.nn
        # Initialize on CPU in an isolated RNG scope.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.budget.seed)
            net = nn.Sequential(
                nn.Linear(d + 32, self.width),
                nn.SiLU(),
                nn.Linear(self.width, self.width),
                nn.SiLU(),
                nn.Linear(self.width, d),
            ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
        rng = torch.Generator(device=device).manual_seed(self.budget.seed)
        for _ in range(self.epochs):
            for idx in torch.randperm(n, device=device, generator=rng).split(
                self.budget.batch_size
            ):
                t = torch.randint(self.steps, (len(idx),), device=device, generator=rng)
                noise = torch.randn((len(idx), d), device=device, generator=rng)
                ab = self.cumulative_[t, None]
                noisy = ab.sqrt() * x[idx] + (1 - ab).sqrt() * noise
                loss = nn.functional.mse_loss(net(torch.cat([noisy, self._time(t)], 1)), noise)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.network_ = net.eval()
        self.ready_ = True
        return self

    def generate(self, n: int, seed: int | None = None) -> pd.DataFrame:
        self._check()
        if n < 1:
            raise ContractError("Positive sample count required")
        torch = require("torch", "deep-learning")
        rng = torch.Generator(device=self.device_).manual_seed(
            self.budget.seed + 1 if seed is None else seed
        )
        self.budget.check_bytes(n * len(self.columns_) * 32)
        batches = []
        with torch.no_grad():
            for start in range(0, n, self.budget.batch_size):
                size = min(n - start, self.budget.batch_size)
                x = torch.randn((size, len(self.columns_)), generator=rng, device=self.device_)
                for t in reversed(range(self.steps)):
                    time = self._time(torch.full((size,), t, device=self.device_))
                    noise = self.network_(torch.cat([x, time], 1))
                    a, ab = self.alpha_[t], self.cumulative_[t]
                    previous = self.cumulative_[t - 1] if t else 1.0
                    clean = ((x - (1 - ab).sqrt() * noise) / ab.sqrt()).clamp(-5.2, 5.2)
                    x = (previous**0.5 * (1 - a) * clean + a.sqrt() * (1 - previous) * x) / (1 - ab)
                    if t:
                        variance = (1 - previous) * (1 - a) / (1 - ab)
                        x += variance.sqrt() * torch.randn(
                            x.shape, generator=rng, device=self.device_
                        )
                batches.append(x.cpu().numpy())
        return pd.DataFrame(
            self.normalizer_.inverse_transform(np.vstack(batches)), columns=self.columns_
        )
