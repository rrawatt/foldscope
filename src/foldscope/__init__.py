"""Foldscope. Composable model development and independent validation."""

from .benchmarking import Benchmark
from .catalog import default_registry
from .checkpoints import Checkpoints
from .core.base import ContractError, DependencyError
from .core.config import Budget
from .core.dependencies import check_dependencies
from .core.policy import Settings, configure, settings
from .core.registry import Capability, Registry
from .core.resources import hardware, preflight
from .diagnostics import environment
from .experiments import Experiment, fingerprint
from .guidance import diagnose
from .models import Model
from .pipelines import MLPipeline
from .validation import IndependentValidation, Rule
from .visualisation import diagnostic_plot

__version__ = "1.0.0+validation"
__all__ = [
    "diagnostic_plot",
    "Experiment",
    "fingerprint",
    "Settings",
    "settings",
    "configure",
    "hardware",
    "preflight",
    "Checkpoints",
    "diagnose",
    "environment",
    "IndependentValidation",
    "Rule",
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
