"""Predictable-Spread Regularization benchmark suite."""

from .interface import BaseJEPAObjective, ObjectiveFactory, call_objective, validate_objective
from .baselines import BASELINES, PureJEPA, SIGReg, VICReg

__all__ = [
    "BaseJEPAObjective",
    "ObjectiveFactory",
    "call_objective",
    "validate_objective",
    "PureJEPA",
    "VICReg",
    "SIGReg",
    "BASELINES",
]
