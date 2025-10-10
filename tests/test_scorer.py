"""
Tests for GADS evaluation and scoring system
"""

import pytest
import tempfile
import os
import json
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from gads.eval.scorer import (
    EventMatch, ClassificationMetrics, TemporalMetrics, EvaluationResults,
    AnomalyDetectionEvaluator, save_evaluation_results, load_evaluation_results
)
from gads.gen.ground_truth import GroundTruthEvent
from gads.detect.event_logger import DetectionEvent
from gads import AnomalyTypes, Severity


class TestClassificationMetrics:
    """Test cases for ClassificationMetrics class"""
    
    def test_metrics_initialization(self):
        """Test metrics initialization"""
        metrics = ClassificationMetrics("SYS_BLACK")
        
        assert metrics.anomaly_type == "SYS_BLACK"
        assert metrics.true_positives == 0
        assert metrics.false_positives == 0
        assert metrics.false_negatives == 0
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0
        assert metrics.support == 0
    
    def test_perfect_metrics_calculation(self):
        """Test calculation with perfect scores"""
        metrics = ClassificationMetrics("test")
        metrics.true_positives = 10
        metrics.false_positives = 0
        metrics.false_negatives = 0
        
        metrics.calculate_metrics()
        
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1_score == 1.0
    
    def test_mixed_metrics_calculation(self):
        """Test calculation with mixed results"""
        metrics = ClassificationMetrics("test")
        metrics.true_positives = 8
        metrics.false_positives = 2
        metrics.false_negatives = 3
        
        metrics.calculate_metrics()
        
        # Precision = TP / (TP + FP) = 8 / (8 + 2) = 0.8
        assert metrics.precision == 0.8
        # Recall = TP / (TP + FN) = 8 / (8 + 3) = 8/11 ≈ 0.727
        assert abs(metrics.recall - 8/11) < 1e-6
        # F1 = 2 * (P * R) / (P + R)
        expected_f1 = 2 * (0.8 * 8/11) / (0.8 + 8/11)
        assert abs(metrics.f1_score - expected_f1) < 1e-6
    
    def test_zero_division_handling(self):
        """Test handling of zero division cases"""
        metrics = ClassificationMetrics("test")
        metrics.true_positives = 0
        metrics.false_positives = 0
        metrics.false_negatives = 0
        
        metrics.calculate_metrics()
        
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0


class TestEventMatch:
    """Test cases for EventMatch class"""
    
    def test_event_match_creation(self):
        """Test event match creation"""
        gt_event = GroundTruthEvent(
            start_time=1.0,
            duration=0.5,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            severity=Severity.HIGH,
            parameters={'test': True}
        )
        
        det_event = DetectionEvent(
            timestamp=1.2,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            confidence=0.95,
            severity=Severity.HIGH,
            frame_idx=72,
            detector_name='test_detector'
        )
        
        match = EventMatch(
            gt_event=gt_event,
            det_event=det_event,
            temporal_iou=0.8,
            time_offset=0.2,
            confidence=0.95
        )
        
        assert match.gt_event == gt_event
        assert match.det_event == det_event
        assert match.temporal_iou == 0.8
        assert match.time_offset == 0.2
        assert match.confidence == 0.95


class TestAnomalyDetectionEvaluator:
    """Test cases for AnomalyDetectionEvaluator class"""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization"""
        evaluator = AnomalyDetectionEvaluator(
            temporal_tolerance=1.0,
            min_temporal_iou=0.2,
            confidence_threshold=0.7,
            strict_type_matching=False
        )
        
        assert evaluator.temporal_tolerance == 1.0
        assert evaluator.min_temporal_iou == 0.2
        assert evaluator.confidence_threshold == 0.7
        assert evaluator.strict_type_matching == False
    
    def test_temporal_iou_calculation_point_detection(self):
        """Test temporal IoU calculation for point detections"""
        evaluator = AnomalyDetectionEvaluator()
        
        # Detection within event window
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 1.5, 0.0)
        assert iou == 1.0
        
        # Detection at event start
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 1.0, 0.0)
        assert iou == 1.0
        
        # Detection at event end
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 2.0, 0.0)
        assert iou == 1.0
        
        # Detection outside event window
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 2.5, 0.0)
        assert iou == 0.0
        
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 0.5, 0.0)
        assert iou == 0.0
    
    def test_temporal_iou_calculation_range_detection(self):
        """Test temporal IoU calculation for range detections"""
        evaluator = AnomalyDetectionEvaluator()
        
        # Perfect overlap
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 1.0, 1.0)
        assert iou == 1.0
        
        # Partial overlap
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 1.5, 1.0)
        # GT: [1.0, 2.0], Det: [1.5, 2.5]
        # Intersection: [1.5, 2.0] = 0.5
        # Union: [1.0, 2.5] = 1.5
        # IoU = 0.5 / 1.5 = 1/3
        assert abs(iou - 1/3) < 1e-6
        
        # No overlap
        iou = evaluator.calculate_temporal_iou(1.0, 2.0, 3.0, 1.0)
        assert iou == 0.0
    
    def test_event_matching_perfect_case(self):
        """Test event matching with perfect matches"""
        evaluator = AnomalyDetectionEvaluator(
            temporal_tolerance=0.5,
            min_temporal_iou=0.1,
            confidence_threshold=0.5
        )
        
        # Create ground truth events
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(3.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {})
        ]
        
        # Create matching detection events
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),
            DetectionEvent(3.1, AnomalyTypes.PERF_FREEZE, 0.87, Severity.MEDIUM, 186, 'detector2')
        ]
        
        matches, unmatched_gt, unmatched_det = evaluator.match_events(gt_events, det_events)
        
        assert len(matches) == 2
        assert len(unmatched_gt) == 0
        assert len(unmatched_det) == 0
        
        # Check first match
        match1 = matches[0]
        assert match1.gt_event.anomaly_type == AnomalyTypes.SYS_BLACK
        assert match1.det_event.anomaly_type == AnomalyTypes.SYS_BLACK
        assert match1.time_offset == 0.1
        assert match1.temporal_iou == 1.0  # Point detection within window
    
    def test_event_matching_with_mismatches(self):
        """Test event matching with some mismatches"""
        evaluator = AnomalyDetectionEvaluator(
            temporal_tolerance=0.3,
            min_temporal_iou=0.1,
            confidence_threshold=0.6
        )
        
        # Create ground truth events
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(3.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {})
        ]
        
        # Create detection events with one mismatch and one low confidence
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),  # Match
            DetectionEvent(2.0, AnomalyTypes.SYS_WHITE, 0.85, Severity.LOW, 120, 'detector2'),  # No match (too far)
            DetectionEvent(3.8, AnomalyTypes.PERF_FREEZE, 0.45, Severity.MEDIUM, 228, 'detector3')  # Low confidence
        ]
        
        matches, unmatched_gt, unmatched_det = evaluator.match_events(gt_events, det_events)
        
        assert len(matches) == 1  # Only first event matched
        assert len(unmatched_gt) == 1  # PERF_FREEZE not matched
        assert len(unmatched_det) == 1  # SYS_WHITE not matched (low confidence filtered out)
        
        # Check the match
        match = matches[0]
        assert match.gt_event.anomaly_type == AnomalyTypes.SYS_BLACK
        assert match.det_event.anomaly_type == AnomalyTypes.SYS_BLACK
    
    def test_strict_type_matching(self):
        """Test strict type matching behavior"""
        evaluator = AnomalyDetectionEvaluator(
            temporal_tolerance=0.5,
            min_temporal_iou=0.1,
            confidence_threshold=0.5,
            strict_type_matching=True
        )
        
        # Create ground truth and detection with different types
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {})
        ]
        
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_WHITE, 0.95, Severity.HIGH, 66, 'detector1')  # Different type
        ]
        
        matches, unmatched_gt, unmatched_det = evaluator.match_events(gt_events, det_events)
        
        assert len(matches) == 0
        assert len(unmatched_gt) == 1
        assert len(unmatched_det) == 1
        
        # Test with non-strict matching
        evaluator.strict_type_matching = False
        matches, unmatched_gt, unmatched_det = evaluator.match_events(gt_events, det_events)
        
        assert len(matches) == 1  # Should match now
        assert len(unmatched_gt) == 0
        assert len(unmatched_det) == 0
    
    def test_classification_metrics_calculation(self):
        """Test classification metrics calculation"""
        evaluator = AnomalyDetectionEvaluator()
        
        # Create test data
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(2.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(3.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {})
        ]
        
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),
            DetectionEvent(4.0, AnomalyTypes.SYS_WHITE, 0.85, Severity.LOW, 240, 'detector2')  # False positive
        ]
        
        # Create matches (simulate matching process)
        matches = [
            EventMatch(gt_events[0], det_events[0], 1.0, 0.1, 0.95)
        ]
        unmatched_gt = [gt_events[1], gt_events[2]]  # 2 false negatives
        unmatched_det = [det_events[1]]  # 1 false positive
        
        overall, per_class = evaluator.calculate_classification_metrics(matches, unmatched_gt, unmatched_det)
        
        # Check overall metrics
        assert overall.true_positives == 1
        assert overall.false_positives == 1
        assert overall.false_negatives == 2
        assert overall.support == 3
        
        # Precision = 1 / (1 + 1) = 0.5
        assert overall.precision == 0.5
        # Recall = 1 / (1 + 2) = 1/3
        assert abs(overall.recall - 1/3) < 1e-6
        
        # Check per-class metrics
        assert AnomalyTypes.SYS_BLACK in per_class
        assert AnomalyTypes.PERF_FREEZE in per_class
        assert AnomalyTypes.SYS_WHITE in per_class
        
        black_metrics = per_class[AnomalyTypes.SYS_BLACK]
        assert black_metrics.true_positives == 1
        assert black_metrics.false_negatives == 1  # One SYS_BLACK was missed
        assert black_metrics.support == 2
    
    def test_temporal_metrics_calculation(self):
        """Test temporal metrics calculation"""
        evaluator = AnomalyDetectionEvaluator()
        
        # Create test matches with various latencies
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(2.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {}),
            GroundTruthEvent(3.0, 0.8, AnomalyTypes.SYS_WHITE, Severity.LOW, {}),
            GroundTruthEvent(4.0, 0.2, AnomalyTypes.VIS_SCREEN_TEAR, Severity.HIGH, {})  # Transient
        ]
        
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),      # +0.1s
            DetectionEvent(1.9, AnomalyTypes.PERF_FREEZE, 0.87, Severity.MEDIUM, 114, 'detector2'), # -0.1s
            DetectionEvent(3.3, AnomalyTypes.SYS_WHITE, 0.75, Severity.LOW, 198, 'detector3'),      # +0.3s
            DetectionEvent(4.05, AnomalyTypes.VIS_SCREEN_TEAR, 0.88, Severity.HIGH, 243, 'detector4') # +0.05s
        ]
        
        matches = [
            EventMatch(gt_events[0], det_events[0], 1.0, 0.1, 0.95),
            EventMatch(gt_events[1], det_events[1], 1.0, -0.1, 0.87),
            EventMatch(gt_events[2], det_events[2], 1.0, 0.3, 0.75),
            EventMatch(gt_events[3], det_events[3], 1.0, 0.05, 0.88)
        ]
        
        temporal_metrics = evaluator.calculate_temporal_metrics(matches)
        
        # Check latency calculations
        expected_mean_latency = (0.1 + (-0.1) + 0.3 + 0.05) / 4  # 0.0875
        assert abs(temporal_metrics.mean_detection_latency - expected_mean_latency) < 1e-6
        
        expected_median_latency = np.median([0.1, -0.1, 0.3, 0.05])  # 0.075
        assert abs(temporal_metrics.median_detection_latency - expected_median_latency) < 1e-6
        
        # Check temporal precision
        within_200ms = sum(1 for latency in [0.1, -0.1, 0.3, 0.05] if abs(latency) <= 0.2)  # 3 out of 4
        assert temporal_metrics.temporal_precision_200ms == 3/4
        
        within_500ms = 4  # All within 500ms
        assert temporal_metrics.temporal_precision_500ms == 1.0
        
        # Check transient recall (events ≤500ms duration)
        # gt_events[3] has duration 0.2s (≤500ms) and was matched
        assert temporal_metrics.transient_recall == 1.0
    
    def test_confusion_matrix_building(self):
        """Test confusion matrix building"""
        evaluator = AnomalyDetectionEvaluator()
        
        # Create test data
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(2.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(3.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {})
        ]
        
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),     # Correct
            DetectionEvent(2.1, AnomalyTypes.SYS_WHITE, 0.85, Severity.HIGH, 126, 'detector2'),   # Wrong type
            DetectionEvent(4.0, AnomalyTypes.VIS_SCREEN_TEAR, 0.75, Severity.LOW, 240, 'detector3') # False positive
        ]
        
        # Create matches
        matches = [
            EventMatch(gt_events[0], det_events[0], 1.0, 0.1, 0.95),  # SYS_BLACK -> SYS_BLACK (correct)
            EventMatch(gt_events[1], det_events[1], 1.0, 0.1, 0.85)   # SYS_BLACK -> SYS_WHITE (wrong)
        ]
        unmatched_gt = [gt_events[2]]  # PERF_FREEZE missed
        unmatched_det = [det_events[2]]  # VIS_SCREEN_TEAR false positive
        
        confusion_matrix = evaluator.build_confusion_matrix(matches, unmatched_gt, unmatched_det)
        
        # Check matrix structure
        assert AnomalyTypes.SYS_BLACK in confusion_matrix
        assert AnomalyTypes.PERF_FREEZE in confusion_matrix
        assert 'FALSE_POSITIVE' in confusion_matrix
        
        # Check specific entries
        assert confusion_matrix[AnomalyTypes.SYS_BLACK][AnomalyTypes.SYS_BLACK] == 1  # Correct classification
        assert confusion_matrix[AnomalyTypes.SYS_BLACK][AnomalyTypes.SYS_WHITE] == 1   # Misclassification
        assert confusion_matrix[AnomalyTypes.PERF_FREEZE]['MISSED'] == 1               # Missed detection
        assert confusion_matrix['FALSE_POSITIVE'][AnomalyTypes.VIS_SCREEN_TEAR] == 1   # False positive
    
    def test_full_evaluation_from_events(self):
        """Test complete evaluation from event lists"""
        evaluator = AnomalyDetectionEvaluator(
            temporal_tolerance=0.5,
            min_temporal_iou=0.1,
            confidence_threshold=0.6
        )
        
        # Create comprehensive test data
        gt_events = [
            GroundTruthEvent(1.0, 0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, {}),
            GroundTruthEvent(3.0, 0.3, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, {}),
            GroundTruthEvent(5.0, 0.2, AnomalyTypes.VIS_SCREEN_TEAR, Severity.LOW, {})
        ]
        
        det_events = [
            DetectionEvent(1.1, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 66, 'detector1'),      # Match
            DetectionEvent(3.2, AnomalyTypes.PERF_FREEZE, 0.87, Severity.MEDIUM, 192, 'detector2'), # Match
            DetectionEvent(6.0, AnomalyTypes.SYS_WHITE, 0.75, Severity.LOW, 360, 'detector3'),      # False positive
            DetectionEvent(7.0, AnomalyTypes.VIS_SCREEN_TEAR, 0.45, Severity.LOW, 420, 'detector4') # Low confidence
        ]
        
        results = evaluator.evaluate_from_events(gt_events, det_events)
        
        # Check results structure
        assert isinstance(results, EvaluationResults)
        assert len(results.matches) == 2
        assert len(results.unmatched_gt) == 1  # VIS_SCREEN_TEAR missed
        assert len(results.unmatched_det) == 1  # SYS_WHITE false positive (low confidence filtered)
        
        # Check overall metrics
        assert results.overall_metrics.true_positives == 2
        assert results.overall_metrics.false_positives == 1
        assert results.overall_metrics.false_negatives == 1
        assert results.overall_metrics.precision == 2/3
        assert results.overall_metrics.recall == 2/3
        
        # Check per-class metrics
        assert AnomalyTypes.SYS_BLACK in results.per_class_metrics
        assert AnomalyTypes.PERF_FREEZE in results.per_class_metrics
        assert AnomalyTypes.VIS_SCREEN_TEAR in results.per_class_metrics
        
        # Check temporal metrics
        assert results.temporal_metrics.mean_detection_latency == (0.1 + 0.2) / 2  # 0.15
        
        # Check configuration
        assert results.evaluation_config['temporal_tolerance'] == 0.5
        assert results.evaluation_config['confidence_threshold'] == 0.6


class TestEvaluationResults:
    """Test cases for EvaluationResults class"""
    
    def test_results_to_dict(self):
        """Test conversion of results to dictionary"""
        # Create test results
        overall_metrics = ClassificationMetrics("overall")
        overall_metrics.precision = 0.8
        overall_metrics.recall = 0.75
        overall_metrics.f1_score = 0.77
        overall_metrics.true_positives = 6
        overall_metrics.false_positives = 2
        overall_metrics.false_negatives = 2
        overall_metrics.support = 8
        
        temporal_metrics = TemporalMetrics()
        temporal_metrics.mean_detection_latency = 0.15
        temporal_metrics.temporal_precision_200ms = 0.9
        
        results = EvaluationResults(
            overall_metrics=overall_metrics,
            temporal_metrics=temporal_metrics,
            evaluation_config={'test': True}
        )
        
        results_dict = results.to_dict()
        
        # Check structure
        assert 'overall_metrics' in results_dict
        assert 'temporal_metrics' in results_dict
        assert 'per_class_metrics' in results_dict
        assert 'confusion_matrix' in results_dict
        assert 'summary' in results_dict
        assert 'evaluation_config' in results_dict
        
        # Check values
        assert results_dict['overall_metrics']['precision'] == 0.8
        assert results_dict['overall_metrics']['recall'] == 0.75
        assert results_dict['temporal_metrics']['mean_detection_latency'] == 0.15
        assert results_dict['evaluation_config']['test'] == True


class TestSaveLoadResults:
    """Test cases for saving and loading evaluation results"""
    
    def test_save_and_load_results(self):
        """Test saving and loading evaluation results"""
        # Create test results
        overall_metrics = ClassificationMetrics("overall")
        overall_metrics.precision = 0.85
        overall_metrics.recall = 0.80
        overall_metrics.f1_score = 0.82
        
        results = EvaluationResults(overall_metrics=overall_metrics)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Save results
            save_evaluation_results(results, temp_path)
            
            # Load results
            loaded_results = load_evaluation_results(temp_path)
            
            # Check loaded data
            assert loaded_results['overall_metrics']['precision'] == 0.85
            assert loaded_results['overall_metrics']['recall'] == 0.80
            assert loaded_results['overall_metrics']['f1_score'] == 0.82
            
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    pytest.main([__file__])