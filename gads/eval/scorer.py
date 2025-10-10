"""
GADS Evaluation and Scoring System

This module provides comprehensive evaluation metrics for comparing detection results
against ground truth data, including precision, recall, F1 scores, temporal IoU,
and event-level matching.
"""

import json
import numpy as np
from typing import List, Dict, Tuple, Optional, Set, Any
from dataclasses import dataclass, field
from collections import defaultdict
import logging

from gads import AnomalyTypes, Severity
from gads.gen.ground_truth import GroundTruthEvent, load_ground_truth_events
from gads.detect.event_logger import DetectionEvent, load_detection_events


logger = logging.getLogger(__name__)


@dataclass
class EventMatch:
    """Represents a match between ground truth and detection events"""
    gt_event: GroundTruthEvent
    det_event: DetectionEvent
    temporal_iou: float
    time_offset: float  # Detection time - GT start time
    confidence: float


@dataclass
class ClassificationMetrics:
    """Classification metrics for a specific anomaly type"""
    anomaly_type: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    support: int = 0  # Number of ground truth events
    
    def calculate_metrics(self):
        """Calculate precision, recall, and F1 score"""
        if self.true_positives + self.false_positives > 0:
            self.precision = self.true_positives / (self.true_positives + self.false_positives)
        else:
            self.precision = 0.0
            
        if self.true_positives + self.false_negatives > 0:
            self.recall = self.true_positives / (self.true_positives + self.false_negatives)
        else:
            self.recall = 0.0
            
        if self.precision + self.recall > 0:
            self.f1_score = 2 * (self.precision * self.recall) / (self.precision + self.recall)
        else:
            self.f1_score = 0.0


@dataclass
class TemporalMetrics:
    """Temporal evaluation metrics"""
    mean_detection_latency: float = 0.0
    median_detection_latency: float = 0.0
    latency_std: float = 0.0
    mean_temporal_iou: float = 0.0
    temporal_precision_200ms: float = 0.0  # Within ±200ms
    temporal_precision_500ms: float = 0.0  # Within ±500ms
    transient_recall: float = 0.0  # For events ≤500ms duration


@dataclass
class EvaluationResults:
    """Complete evaluation results"""
    overall_metrics: ClassificationMetrics = field(default_factory=lambda: ClassificationMetrics("overall"))
    per_class_metrics: Dict[str, ClassificationMetrics] = field(default_factory=dict)
    temporal_metrics: TemporalMetrics = field(default_factory=TemporalMetrics)
    matches: List[EventMatch] = field(default_factory=list)
    unmatched_gt: List[GroundTruthEvent] = field(default_factory=list)
    unmatched_det: List[DetectionEvent] = field(default_factory=list)
    confusion_matrix: Dict[str, Dict[str, int]] = field(default_factory=dict)
    evaluation_config: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary for JSON serialization"""
        return {
            'overall_metrics': {
                'precision': self.overall_metrics.precision,
                'recall': self.overall_metrics.recall,
                'f1_score': self.overall_metrics.f1_score,
                'true_positives': self.overall_metrics.true_positives,
                'false_positives': self.overall_metrics.false_positives,
                'false_negatives': self.overall_metrics.false_negatives,
                'support': self.overall_metrics.support
            },
            'per_class_metrics': {
                anomaly_type: {
                    'precision': metrics.precision,
                    'recall': metrics.recall,
                    'f1_score': metrics.f1_score,
                    'true_positives': metrics.true_positives,
                    'false_positives': metrics.false_positives,
                    'false_negatives': metrics.false_negatives,
                    'support': metrics.support
                }
                for anomaly_type, metrics in self.per_class_metrics.items()
            },
            'temporal_metrics': {
                'mean_detection_latency': self.temporal_metrics.mean_detection_latency,
                'median_detection_latency': self.temporal_metrics.median_detection_latency,
                'latency_std': self.temporal_metrics.latency_std,
                'mean_temporal_iou': self.temporal_metrics.mean_temporal_iou,
                'temporal_precision_200ms': self.temporal_metrics.temporal_precision_200ms,
                'temporal_precision_500ms': self.temporal_metrics.temporal_precision_500ms,
                'transient_recall': self.temporal_metrics.transient_recall
            },
            'confusion_matrix': self.confusion_matrix,
            'summary': {
                'total_matches': len(self.matches),
                'unmatched_ground_truth': len(self.unmatched_gt),
                'unmatched_detections': len(self.unmatched_det),
                'total_ground_truth_events': len(self.matches) + len(self.unmatched_gt),
                'total_detection_events': len(self.matches) + len(self.unmatched_det)
            },
            'evaluation_config': self.evaluation_config
        }


class AnomalyDetectionEvaluator:
    """
    Evaluates anomaly detection performance by comparing detection results
    against ground truth events.
    """
    
    def __init__(self, 
                 temporal_tolerance: float = 0.5,
                 min_temporal_iou: float = 0.1,
                 confidence_threshold: float = 0.5,
                 strict_type_matching: bool = True):
        """
        Initialize evaluator with configuration parameters.
        
        Args:
            temporal_tolerance: Maximum time difference for event matching (seconds)
            min_temporal_iou: Minimum temporal IoU for valid match
            confidence_threshold: Minimum confidence for detection to be considered
            strict_type_matching: Whether to require exact anomaly type matching
        """
        self.temporal_tolerance = temporal_tolerance
        self.min_temporal_iou = min_temporal_iou
        self.confidence_threshold = confidence_threshold
        self.strict_type_matching = strict_type_matching
        
        logger.info(f"Initialized evaluator with temporal_tolerance={temporal_tolerance}s, "
                   f"min_temporal_iou={min_temporal_iou}, confidence_threshold={confidence_threshold}")
    
    def calculate_temporal_iou(self, 
                              gt_start: float, gt_end: float,
                              det_time: float, det_duration: float = 0.0) -> float:
        """
        Calculate temporal Intersection over Union (IoU) between ground truth
        event and detection.
        
        Args:
            gt_start: Ground truth event start time
            gt_end: Ground truth event end time
            det_time: Detection timestamp
            det_duration: Detection duration (0 for point detection)
            
        Returns:
            Temporal IoU score (0.0 to 1.0)
        """
        if det_duration == 0.0:
            # Point detection - check if it falls within GT event
            if gt_start <= det_time <= gt_end:
                return 1.0
            else:
                return 0.0
        
        # Range-based IoU calculation
        det_start = det_time
        det_end = det_time + det_duration
        
        # Calculate intersection
        intersection_start = max(gt_start, det_start)
        intersection_end = min(gt_end, det_end)
        intersection = max(0, intersection_end - intersection_start)
        
        # Calculate union
        union_start = min(gt_start, det_start)
        union_end = max(gt_end, det_end)
        union = union_end - union_start
        
        return intersection / union if union > 0 else 0.0
    
    def match_events(self, 
                    ground_truth: List[GroundTruthEvent],
                    detections: List[DetectionEvent]) -> Tuple[List[EventMatch], 
                                                              List[GroundTruthEvent], 
                                                              List[DetectionEvent]]:
        """
        Match detection events to ground truth events based on temporal overlap
        and anomaly type.
        
        Args:
            ground_truth: List of ground truth events
            detections: List of detection events
            
        Returns:
            Tuple of (matches, unmatched_gt, unmatched_detections)
        """
        matches = []
        unmatched_gt = ground_truth.copy()
        unmatched_det = [det for det in detections if det.confidence >= self.confidence_threshold]
        
        # Sort events by timestamp for efficient matching
        unmatched_gt.sort(key=lambda x: x.start_time)
        unmatched_det.sort(key=lambda x: x.timestamp)
        
        # Find best matches using greedy approach
        for gt_event in ground_truth:
            best_match = None
            best_iou = 0.0
            best_det_idx = -1
            
            for det_idx, det_event in enumerate(unmatched_det):
                # Skip if confidence too low
                if det_event.confidence < self.confidence_threshold:
                    continue
                
                # Check temporal proximity
                time_diff = abs(det_event.timestamp - gt_event.start_time)
                if time_diff > self.temporal_tolerance:
                    continue
                
                # Check type matching if strict
                if self.strict_type_matching and det_event.anomaly_type != gt_event.anomaly_type:
                    continue
                
                # Calculate temporal IoU
                temporal_iou = self.calculate_temporal_iou(
                    gt_event.start_time, 
                    gt_event.start_time + gt_event.duration,
                    det_event.timestamp
                )
                
                # Check if this is the best match so far
                if temporal_iou >= self.min_temporal_iou and temporal_iou > best_iou:
                    best_match = det_event
                    best_iou = temporal_iou
                    best_det_idx = det_idx
            
            # If we found a valid match, record it
            if best_match is not None:
                match = EventMatch(
                    gt_event=gt_event,
                    det_event=best_match,
                    temporal_iou=best_iou,
                    time_offset=best_match.timestamp - gt_event.start_time,
                    confidence=best_match.confidence
                )
                matches.append(match)
                
                # Remove matched events from unmatched lists
                if gt_event in unmatched_gt:
                    unmatched_gt.remove(gt_event)
                if best_det_idx >= 0:
                    unmatched_det.pop(best_det_idx)
        
        logger.info(f"Matched {len(matches)} events, {len(unmatched_gt)} unmatched GT, "
                   f"{len(unmatched_det)} unmatched detections")
        
        return matches, unmatched_gt, unmatched_det
    
    def calculate_classification_metrics(self, 
                                       matches: List[EventMatch],
                                       unmatched_gt: List[GroundTruthEvent],
                                       unmatched_det: List[DetectionEvent]) -> Tuple[ClassificationMetrics, Dict[str, ClassificationMetrics]]:
        """
        Calculate overall and per-class classification metrics.
        
        Args:
            matches: List of matched events
            unmatched_gt: Unmatched ground truth events (false negatives)
            unmatched_det: Unmatched detection events (false positives)
            
        Returns:
            Tuple of (overall_metrics, per_class_metrics)
        """
        # Initialize metrics containers
        overall = ClassificationMetrics("overall")
        per_class = defaultdict(lambda: ClassificationMetrics(""))
        
        # Count true positives from matches
        for match in matches:
            anomaly_type = match.gt_event.anomaly_type
            overall.true_positives += 1
            per_class[anomaly_type].true_positives += 1
            per_class[anomaly_type].anomaly_type = anomaly_type
        
        # Count false negatives from unmatched ground truth
        for gt_event in unmatched_gt:
            anomaly_type = gt_event.anomaly_type
            overall.false_negatives += 1
            per_class[anomaly_type].false_negatives += 1
            per_class[anomaly_type].anomaly_type = anomaly_type
        
        # Count false positives from unmatched detections
        for det_event in unmatched_det:
            if det_event.confidence >= self.confidence_threshold:
                anomaly_type = det_event.anomaly_type
                overall.false_positives += 1
                per_class[anomaly_type].false_positives += 1
                per_class[anomaly_type].anomaly_type = anomaly_type
        
        # Calculate support (total ground truth events per class)
        all_gt_events = [match.gt_event for match in matches] + unmatched_gt
        for gt_event in all_gt_events:
            anomaly_type = gt_event.anomaly_type
            per_class[anomaly_type].support += 1
            overall.support += 1
        
        # Calculate metrics
        overall.calculate_metrics()
        for metrics in per_class.values():
            metrics.calculate_metrics()
        
        return overall, dict(per_class)
    
    def calculate_temporal_metrics(self, matches: List[EventMatch]) -> TemporalMetrics:
        """
        Calculate temporal evaluation metrics from matched events.
        
        Args:
            matches: List of matched events
            
        Returns:
            TemporalMetrics object
        """
        if not matches:
            return TemporalMetrics()
        
        # Calculate detection latencies
        latencies = [match.time_offset for match in matches]
        temporal_ious = [match.temporal_iou for match in matches]
        
        metrics = TemporalMetrics()
        metrics.mean_detection_latency = np.mean(latencies)
        metrics.median_detection_latency = np.median(latencies)
        metrics.latency_std = np.std(latencies)
        metrics.mean_temporal_iou = np.mean(temporal_ious)
        
        # Calculate temporal precision within time windows
        within_200ms = sum(1 for latency in latencies if abs(latency) <= 0.2)
        within_500ms = sum(1 for latency in latencies if abs(latency) <= 0.5)
        
        metrics.temporal_precision_200ms = within_200ms / len(matches)
        metrics.temporal_precision_500ms = within_500ms / len(matches)
        
        # Calculate transient event recall (events ≤500ms duration)
        transient_matches = [match for match in matches if match.gt_event.duration <= 0.5]
        all_transient_gt = [match.gt_event for match in matches if match.gt_event.duration <= 0.5]
        
        if all_transient_gt:
            metrics.transient_recall = len(transient_matches) / len(all_transient_gt)
        
        return metrics
    
    def build_confusion_matrix(self, 
                              matches: List[EventMatch],
                              unmatched_gt: List[GroundTruthEvent],
                              unmatched_det: List[DetectionEvent]) -> Dict[str, Dict[str, int]]:
        """
        Build confusion matrix for anomaly type classification.
        
        Args:
            matches: List of matched events
            unmatched_gt: Unmatched ground truth events
            unmatched_det: Unmatched detection events
            
        Returns:
            Confusion matrix as nested dictionary
        """
        # Get all anomaly types
        all_types = set()
        for match in matches:
            all_types.add(match.gt_event.anomaly_type)
            all_types.add(match.det_event.anomaly_type)
        for event in unmatched_gt:
            all_types.add(event.anomaly_type)
        for event in unmatched_det:
            all_types.add(event.anomaly_type)
        
        # Initialize confusion matrix
        confusion_matrix = {gt_type: {det_type: 0 for det_type in all_types} 
                           for gt_type in all_types}
        
        # Add special categories for unmatched events
        for gt_type in all_types:
            confusion_matrix[gt_type]['MISSED'] = 0
        confusion_matrix['FALSE_POSITIVE'] = {det_type: 0 for det_type in all_types}
        
        # Fill confusion matrix
        for match in matches:
            gt_type = match.gt_event.anomaly_type
            det_type = match.det_event.anomaly_type
            confusion_matrix[gt_type][det_type] += 1
        
        for gt_event in unmatched_gt:
            confusion_matrix[gt_event.anomaly_type]['MISSED'] += 1
        
        for det_event in unmatched_det:
            if det_event.confidence >= self.confidence_threshold:
                confusion_matrix['FALSE_POSITIVE'][det_event.anomaly_type] += 1
        
        return confusion_matrix
    
    def evaluate(self, 
                ground_truth_file: str,
                detections_file: str) -> EvaluationResults:
        """
        Perform complete evaluation of detection results against ground truth.
        
        Args:
            ground_truth_file: Path to ground truth JSONL file
            detections_file: Path to detections JSONL file
            
        Returns:
            EvaluationResults object with complete metrics
        """
        logger.info(f"Starting evaluation: GT={ground_truth_file}, Det={detections_file}")
        
        # Load events
        ground_truth = load_ground_truth_events(ground_truth_file)
        detections = load_detection_events(detections_file)
        
        logger.info(f"Loaded {len(ground_truth)} GT events, {len(detections)} detection events")
        
        # Match events
        matches, unmatched_gt, unmatched_det = self.match_events(ground_truth, detections)
        
        # Calculate metrics
        overall_metrics, per_class_metrics = self.calculate_classification_metrics(
            matches, unmatched_gt, unmatched_det)
        temporal_metrics = self.calculate_temporal_metrics(matches)
        confusion_matrix = self.build_confusion_matrix(matches, unmatched_gt, unmatched_det)
        
        # Create results object
        results = EvaluationResults(
            overall_metrics=overall_metrics,
            per_class_metrics=per_class_metrics,
            temporal_metrics=temporal_metrics,
            matches=matches,
            unmatched_gt=unmatched_gt,
            unmatched_det=unmatched_det,
            confusion_matrix=confusion_matrix,
            evaluation_config={
                'temporal_tolerance': self.temporal_tolerance,
                'min_temporal_iou': self.min_temporal_iou,
                'confidence_threshold': self.confidence_threshold,
                'strict_type_matching': self.strict_type_matching
            }
        )
        
        logger.info(f"Evaluation complete: P={overall_metrics.precision:.3f}, "
                   f"R={overall_metrics.recall:.3f}, F1={overall_metrics.f1_score:.3f}")
        
        return results
    
    def evaluate_from_events(self,
                           ground_truth: List[GroundTruthEvent],
                           detections: List[DetectionEvent]) -> EvaluationResults:
        """
        Perform evaluation directly from event lists.
        
        Args:
            ground_truth: List of ground truth events
            detections: List of detection events
            
        Returns:
            EvaluationResults object with complete metrics
        """
        logger.info(f"Starting evaluation from event lists: {len(ground_truth)} GT, {len(detections)} det")
        
        # Match events
        matches, unmatched_gt, unmatched_det = self.match_events(ground_truth, detections)
        
        # Calculate metrics
        overall_metrics, per_class_metrics = self.calculate_classification_metrics(
            matches, unmatched_gt, unmatched_det)
        temporal_metrics = self.calculate_temporal_metrics(matches)
        confusion_matrix = self.build_confusion_matrix(matches, unmatched_gt, unmatched_det)
        
        # Create results object
        results = EvaluationResults(
            overall_metrics=overall_metrics,
            per_class_metrics=per_class_metrics,
            temporal_metrics=temporal_metrics,
            matches=matches,
            unmatched_gt=unmatched_gt,
            unmatched_det=unmatched_det,
            confusion_matrix=confusion_matrix,
            evaluation_config={
                'temporal_tolerance': self.temporal_tolerance,
                'min_temporal_iou': self.min_temporal_iou,
                'confidence_threshold': self.confidence_threshold,
                'strict_type_matching': self.strict_type_matching
            }
        )
        
        return results


def save_evaluation_results(results: EvaluationResults, output_file: str):
    """
    Save evaluation results to JSON file.
    
    Args:
        results: EvaluationResults object
        output_file: Path to output JSON file
    """
    with open(output_file, 'w') as f:
        json.dump(results.to_dict(), f, indent=2)
    
    logger.info(f"Evaluation results saved to {output_file}")


def load_evaluation_results(input_file: str) -> Dict[str, Any]:
    """
    Load evaluation results from JSON file.
    
    Args:
        input_file: Path to input JSON file
        
    Returns:
        Dictionary containing evaluation results
    """
    with open(input_file, 'r') as f:
        results = json.load(f)
    
    logger.info(f"Evaluation results loaded from {input_file}")
    return results