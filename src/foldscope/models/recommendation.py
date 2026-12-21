"""LightGCN for implicit positive user-item interactions."""

from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from ..core.base import Component, ContractError, require
from ..core.config import Budget


class LightGCN(Component):
    def __init__(
        self,
        dimensions: int = 16,
        layers: int = 2,
        epochs: int = 30,
        lr: float = 0.01,
        penalty: float = 1e-4,
        budget: Budget = Budget(),
    ):
        self.dimensions = dimensions
        self.layers = layers
        self.epochs = epochs
        self.lr = lr
        self.penalty = penalty
        self.budget = budget

    def fit(self, events: pd.DataFrame) -> Self:
        self._reset()
        if min(self.dimensions, self.layers, self.epochs, self.lr) <= 0 or self.penalty < 0:
            raise ContractError("Invalid training settings")
        torch = require("torch", "deep-learning")
        device = self.budget.resolve_device()
        rng = np.random.default_rng(self.budget.seed)
        pairs = events[["user", "item"]].drop_duplicates()
        if pairs.empty or pairs.isna().any().any():
            raise ContractError("Need nonmissing positives")
        u, self.users_ = pd.factorize(pairs.user)
        i, self.items_ = pd.factorize(pairs["item"])
        n, m = len(self.users_), len(self.items_)
        self.seen_: list[set[int]] = [set() for _ in range(n)]
        for a, b in zip(u, i, strict=True):
            self.seen_[a].add(int(b))
        if any(len(s) == m for s in self.seen_):
            raise ContractError("Each user needs an unseen item for negative sampling")
        self.budget.check_bytes(
            (n + m) * self.dimensions * 4 * (12 + self.layers * 2) + len(u) * 128
        )
        row, col = np.r_[u, i + n], np.r_[i + n, u]
        degrees = np.bincount(row)
        adj = coo_matrix(
            (1 / np.sqrt(degrees[row] * degrees[col]), (row, col)), shape=(n + m, n + m)
        )
        graph = torch.sparse_coo_tensor(
            torch.tensor(np.stack([adj.row, adj.col]), dtype=torch.long),
            torch.tensor(adj.data, dtype=torch.float32),
            adj.shape,
            check_invariants=True,
            device=device,
        ).coalesce()
        embeddings = torch.nn.Parameter(
            torch.tensor(
                rng.normal(0, 0.1, (n + m, self.dimensions)),
                dtype=torch.float32,
                device=device,
            )
        )
        optimizer = torch.optim.Adam([embeddings], lr=self.lr)

        def propagate() -> Any:
            z = embeddings
            total = z
            for _ in range(self.layers):
                z = torch.sparse.mm(graph, z)
                total = total + z
            return total / (self.layers + 1)

        def negative(user: int) -> int:
            candidate = int(rng.integers(m))
            while candidate in self.seen_[user]:
                candidate = int(rng.integers(m))
            return candidate + n

        for _ in range(self.epochs):
            order = rng.permutation(len(u))
            for batch in range(0, len(u), self.budget.batch_size):
                idx = order[batch : batch + self.budget.batch_size]
                users = u[idx]
                pos = i[idx] + n
                neg = [negative(a) for a in users]
                z = propagate()
                margin = (z[users] * (z[pos] - z[neg])).sum(1)
                regularizer = sum(embeddings[j].square().sum(1).mean() for j in [users, pos, neg])
                loss = torch.nn.functional.softplus(-margin).mean() + self.penalty * regularizer
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.vectors_ = propagate().detach().cpu().numpy()
        self.ready_ = True
        return self

    def recommend(self, user: Any, k: int = 10) -> pd.Series:
        self._check()
        if k < 1 or user not in self.users_:
            raise ContractError("Known user and positive k required")
        idx = self.users_.get_loc(user)
        scores = self.vectors_[len(self.users_) :] @ self.vectors_[idx]
        return (
            pd.Series(scores, index=self.items_)
            .drop(self.items_[list(self.seen_[idx])])
            .nlargest(k)
        )
