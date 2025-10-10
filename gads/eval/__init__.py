"""
GADS Evaluation Module

This module provides comprehensive evaluation capabilities for the Graphical Anomaly
Detection System, including scoring, metrics calculation, and report generation.
"""

from .scorer import (
    EventMatch,
    ClassificationMetrics,
    TemporalMetrics,
    EvaluationResults,
    AnomalyDetectionEvaluator,
    save_evaluation_results,
    load_evaluation_results
)

from .report import (
    EvaluationReportGenerator,
    generate_metrics_summary,
    generate_evaluation_report
)

__all__ = [
    # Scorer classes and functions
    'EventMatch',
    'ClassificationMetrics', 
    'TemporalMetrics',
    'EvaluationResults',
    'AnomalyDetectionEvaluator',
    'save_evaluation_results',
    'load_evaluation_results',
    
    # Report generation
    'EvaluationReportGenerator',
    'generate_metrics_summary',
    'generate_evaluation_report'
]