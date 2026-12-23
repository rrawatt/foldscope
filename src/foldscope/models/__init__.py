"""Predictive and task-specific models."""

from .special import CoxPH, DensityClusters
from .supervised import Model

__all__ = ["Model", "CoxPH", "DensityClusters"]
