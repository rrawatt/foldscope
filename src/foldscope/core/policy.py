"""Context-local settings, diagnostics and scoped warning controls."""

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from .base import ContractError
from .config import Budget


class ExperimentalWarning(UserWarning):
    """An integration still requires independent qualification."""


class PrecisionWarning(UserWarning):
    """Distinct input values may be lost by the backend."""


class HardwareWarning(UserWarning):
    """Hardware cannot meet a requested preference."""


class DataQualityWarning(UserWarning):
    """A data quality issue needs review."""


class LeakageWarning(DataQualityWarning):
    """Features or split boundaries may disclose outcomes."""


class StatisticalWarning(UserWarning):
    """A statistical assumption may be violated."""


class ReproducibilityWarning(UserWarning):
    """An experiment may be difficult to reproduce."""


class DependencyWarning(UserWarning):
    """Optional library or external environment problem."""


class LicensingWarning(UserWarning):
    """The user must check terms for an external artefact."""


class MemoryWarning(HardwareWarning):
    """Estimated memory demand needs review."""


@dataclass(frozen=True)
class Settings:
    """Explicit, immutable configuration. Each override replaces named fields only."""

    budget: Budget = Budget()
    warnings_mode: str = "standard"
    strict_numeric: bool = False
    offline: bool = True
    cache_dir: str | None = None
    rules: tuple[
        tuple[type[Warning], Literal["once", "always", "error", "ignore", "default"]], ...
    ] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.budget, Budget):
            raise ContractError("Use a Budget object")
        if self.warnings_mode not in {"standard", "strict", "verbose"}:
            raise ContractError("Use standard, verbose or strict warnings")
        for category, action in self.rules:
            if (
                not isinstance(category, type)
                or not issubclass(category, Warning)
                or action
                not in {
                    "ignore",
                    "always",
                    "once",
                    "error",
                    "default",
                }
            ):
                raise ContractError("Invalid warning rule")

    def override(self, **changes: Any) -> "Settings":
        return replace(self, **changes)


_ACTIVE: ContextVar[Settings] = ContextVar(
    "foldscope",
    default=Settings(),  # noqa: B039
)


def settings() -> Settings:
    """Resolved configuration in the current execution context."""
    return _ACTIVE.get()


@contextmanager
def configure(**changes: Any) -> Iterator[Settings]:
    """Nest global, experiment, pipeline or component scopes without persistent mutation."""
    if isinstance(changes.get("budget"), dict):
        changes["budget"] = replace(settings().budget, **changes["budget"])
    current = settings().override(**changes)
    token = _ACTIVE.set(current)
    try:
        yield current
    finally:
        _ACTIVE.reset(token)


@contextmanager
def controls() -> Iterator[Settings]:
    """Apply scoped warning filters and NumPy checks. Never change import-time filters."""
    cfg = settings()
    with (
        warnings.catch_warnings(),
        np.errstate(divide="raise", invalid="raise", over="raise")
        if cfg.strict_numeric
        else np.errstate(),
    ):
        if cfg.warnings_mode == "verbose":
            warnings.simplefilter("always")
        elif cfg.warnings_mode == "standard":
            warnings.filterwarnings(
                "once", message=".*(IProgress not found|cache-system uses symlinks).*"
            )
        else:
            for category in (
                RuntimeWarning,
                ConvergenceWarning,
                PrecisionWarning,
                StatisticalWarning,
                LeakageWarning,
            ):
                warnings.simplefilter("error", category)
        for category, action in cfg.rules:
            warnings.simplefilter(action, category)
        try:
            yield cfg
        except FloatingPointError as exc:
            raise ContractError(
                f"Numerical failure: {exc}. Check scaling, bounds and input precision."
            ) from exc


def experimental(name: str) -> None:
    warnings.warn(
        f"{name} is experimental in Foldscope. Training or inference may exhaust RAM or VRAM. "
        "Check the resource budget, use small batches and validate before deployment.",
        ExperimentalWarning,
        stacklevel=3,
    )
