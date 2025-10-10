"""
Detection Service

Real-time anomaly detection from frame streams using heuristic algorithms
and optional lightweight ML models.
"""

from .pipeline import DetectionPipeline
from .heuristics import HeuristicDetector
from .api import DetectionAPI

__all__ = ["DetectionPipeline", "HeuristicDetector", "DetectionAPI"]