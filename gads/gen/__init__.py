"""
Test Generation Framework

Generates synthetic graphics scenes with controlled anomaly injection
and ground truth data for training and evaluation.
"""

from .runner import TestRunner
from .injectors import AnomalyInjector
from .ground_truth import GroundTruthLogger

__all__ = ["TestRunner", "AnomalyInjector", "GroundTruthLogger"]