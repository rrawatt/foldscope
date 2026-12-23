"""Explicit, instance-owned component catalogues."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from .base import ContractError
from .results import Report


@dataclass(frozen=True)
class Capability:
    name: str
    tasks: tuple[str, ...]
    dependencies: tuple[str, ...] = ("scikit-learn",)
    missing: bool = False
    categorical: bool = False
    gpu: bool = False
    probabilities: bool = False
    inputs: str = "finite numeric DataFrame"
    limits: str = "in memory, CPU"
    backend_notes: str = "Only wrapper capabilities advertised."
    family: str = "custom"
    research_maturity: str = "unassessed"
    integration_maturity: str = "custom"
    reference: str = ""
    validation: str = ""
    license: str = "Check distribution terms"
    checkpoint_license: str | None = None
    network: str = "Declared by the extension author"
    reproducibility: str = "Inspect estimator seed and backend version"


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, tuple[Capability, Callable[..., Any]]] = {}

    def register(self, info: Capability, factory: Callable[..., Any]) -> None:
        if not info.name or not info.tasks or not callable(factory) or info.name in self._items:
            raise ContractError(f"Invalid or duplicate registration {info.name!r}")
        self._items[info.name] = (info, factory)

    def list(self, task: str | None = None) -> tuple[Capability, ...]:
        return tuple(m for m, _ in self._items.values() if task is None or task in m.tasks)

    def catalogue(self, task: str | None = None) -> Report:
        """Inspect documentation, limitations and verification advice without fitting."""
        return Report([asdict(entry) for entry in self.list(task)])

    def describe(self, name: str) -> Capability:
        if name not in self._items:
            raise ContractError(f"Unknown component {name!r}")
        return self._items[name][0]

    def create(self, name: str, **params: Any) -> Any:
        self.describe(name)
        return self._items[name][1](**params)
