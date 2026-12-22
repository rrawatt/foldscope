"""Foldscope. Composable model development and independent validation."""

from .benchmarking import Benchmark
from .catalog import default_registry
from .core.base import ContractError, DependencyError
from .core.config import Budget
from .core.dependencies import check_dependencies
from .core.registry import Capability, Registry
from .models import Model
from .pipelines import MLPipeline

__version__ = "1.0.0"
__all__ = [
    "Benchmark",
    "Budget",
    "Capability",
    "ContractError",
    "DependencyError",
    "MLPipeline",
    "Model",
    "Registry",
    "check_dependencies",
    "default_registry",
]
