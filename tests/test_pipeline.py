"""
Tests for GADS detection pipeline
"""

import pytest
import numpy as np
import time
from typing import Dict, Any, List
from unittest.mock import MagicMock

from gads.detect.pipeline import (
    DetectionPipeline, BaseDetector, DetectionResult, FrameBuffer,
    create_detection_pipeline
)
from gads import AnomalyTypes, Severity


class MockDetector(BaseDetector):
    """Mock detector for testing"""
    
    def __init__(self, detector_name: str, config: Dict[str, Any],
                 detection_results: List[Dict[str, Any]] = None):
        super().__init__(detector_name, config)
        self.detection_results = detection_results or []
        self.call_count = 0
        self.last_frame = None
        self.last_frame_idx = None
        self.last_timestamp = None
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Mock detection that returns predefined results"""
        self.call_count += 1
        self.last_frame = frame
        self.last_frame_idx = frame_idx
        self.last_timestamp = timestamp
        
        # Simulate some processing time
        time.sleep(0.001)  # 1ms
        
        return self.detection_results.copy()


class SlowDetector(BaseDetector):
    """Detector that takes a long time to process"""
    
    def __init__(self, detector_name: str, config: Dict[str, Any], delay_ms: float = 10.0):
        super().__init__(detector_name, config)
        self.delay_ms = delay_ms
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Slow detection for performance testing"""
        time.sleep(self.delay_ms / 1000.0)  # Convert ms to seconds
        return [{'type': 'SLOW_DETECTION', 'confidence': 0.8}]


class TestBaseDetector:
    """Test cases for BaseDetector class"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {'enabled': True, 'threshold': 0.5}
        detector = MockDetector('test_detector', config)
        
        assert detector.detector_name == 'test_detector'
        assert detector.config == config
        assert detector.is_enabled == True
        assert len(detector.processing_times) == 0
    
    def test_detector_disabled(self):
        """Test detector with disabled flag"""
        config = {'enabled': False}
        detector = MockDetector('disabled_detector', config)
        
        assert detector.is_enabled == False
    
    def test_detector_default_preprocessing(self):
        """Test default frame preprocessing"""
        detector = MockDetector('test_detector', {})
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        processed = detector.preprocess_frame(frame)
        
        # Default preprocessing should return the same frame
        assert np.array_equal(processed, frame)
    
    def test_performance_stats_empty(self):
        """Test performance stats with no processing times"""
        detector = MockDetector('test_detector', {})
        
        stats = detector.get_performance_stats()
        
        assert stats['avg_time_ms'] == 0.0
        assert stats['min_time_ms'] == 0.0
        assert stats['max_time_ms'] == 0.0
        assert stats['sample_count'] == 0
    
    def test_performance_stats_with_data(self):
        """Test performance stats with processing times"""
        detector = MockDetector('test_detector', {})
        
        # Add some processing times
        detector.processing_times.extend([1.0, 2.0, 3.0, 4.0, 5.0])
        
        stats = detector.get_performance_stats()
        
        assert stats['avg_time_ms'] == 3.0
        assert stats['min_time_ms'] == 1.0
        assert stats['max_time_ms'] == 5.0
        assert stats['sample_count'] == 5


class TestDetectionPipeline:
    """Test cases for DetectionPipeline class"""
    
    def create_test_frame(self, width=320, height=240):
        """Create a test frame"""
        return np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization"""
        config = {
            'frame_stack': 4,
            'preprocessing': {'normalize': True},
            'performance': {'target_latency_ms': 8.0}
        }
        
        pipeline = DetectionPipeline(config)
        
        assert pipeline.config == config
        assert len(pipeline.detectors) == 0
        assert pipeline.frame_history.maxlen == 4
        assert pipeline.target_latency_ms == 8.0
        assert pipeline.total_frames_processed == 0
    
    def test_add_remove_detectors(self):
        """Test adding and removing detectors"""
        pipeline = DetectionPipeline({})
        
        detector1 = MockDetector('detector1', {})
        detector2 = MockDetector('detector2', {})
        
        # Add detectors
        pipeline.add_detector(detector1)
        pipeline.add_detector(detector2)
        
        assert len(pipeline.detectors) == 2
        assert pipeline.get_detector('detector1') == detector1
        assert pipeline.get_detector('detector2') == detector2
        
        # Remove detector
        removed = pipeline.remove_detector('detector1')
        assert removed == True
        assert len(pipeline.detectors) == 1
        assert pipeline.get_detector('detector1') is None
        
        # Try to remove non-existent detector
        removed = pipeline.remove_detector('nonexistent')
        assert removed == False
    
    def test_frame_preprocessing(self):
        """Test frame preprocessing"""
        config = {
            'preprocessing': {
                'normalize': True
            }
        }
        
        pipeline = DetectionPipeline(config)
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)  # White frame
        
        processed = pipeline.preprocess_frame(frame)
        
        # Should be normalized to [0, 1] range
        assert processed.dtype == np.float32
        assert np.allclose(processed, 1.0)
    
    def test_frame_history_update(self):
        """Test frame history buffer"""
        pipeline = DetectionPipeline({'frame_stack': 3})
        
        # Add frames to history
        for i in range(5):
            frame = self.create_test_frame()
            pipeline.update_frame_history(frame, i, i * 0.1, {'frame_id': i})
        
        # Should only keep last 3 frames
        assert len(pipeline.frame_history) == 3
        
        # Check that the last 3 frames are stored
        frame_indices = [fb.frame_idx for fb in pipeline.frame_history]
        assert frame_indices == [2, 3, 4]
    
    def test_process_single_frame(self):
        """Test processing a single frame"""
        pipeline = DetectionPipeline({'target_latency_ms': 10.0})
        
        # Add mock detector
        detection_results = [
            {'type': AnomalyTypes.SYS_BLACK, 'confidence': 0.9, 'severity': Severity.HIGH}
        ]
        detector = MockDetector('test_detector', {}, detection_results)
        pipeline.add_detector(detector)
        
        # Process frame
        frame = self.create_test_frame()
        result = pipeline.process_frame(frame, 0, 0.0)
        
        # Check result
        assert isinstance(result, DetectionResult)
        assert result.frame_idx == 0
        assert result.timestamp == 0.0
        assert len(result.anomalies) == 1
        assert result.anomalies[0]['type'] == AnomalyTypes.SYS_BLACK
        assert result.anomalies[0]['detector'] == 'test_detector'
        assert result.processing_time_ms > 0
        
        # Check that detector was called
        assert detector.call_count == 1
        assert detector.last_frame_idx == 0
        
        # Check pipeline stats
        assert pipeline.total_frames_processed == 1
    
    def test_process_multiple_detectors(self):
        """Test processing with multiple detectors"""
        pipeline = DetectionPipeline({})
        
        # Add multiple detectors
        detector1 = MockDetector('detector1', {}, [
            {'type': AnomalyTypes.SYS_BLACK, 'confidence': 0.8}
        ])
        detector2 = MockDetector('detector2', {}, [
            {'type': AnomalyTypes.PERF_FREEZE, 'confidence': 0.7}
        ])
        
        pipeline.add_detector(detector1)
        pipeline.add_detector(detector2)
        
        # Process frame
        frame = self.create_test_frame()
        result = pipeline.process_frame(frame, 0, 0.0)
        
        # Should have detections from both detectors
        assert len(result.anomalies) == 2
        
        anomaly_types = [a['type'] for a in result.anomalies]
        assert AnomalyTypes.SYS_BLACK in anomaly_types
        assert AnomalyTypes.PERF_FREEZE in anomaly_types
        
        # Check confidence scores
        assert len(result.confidence_scores) == 2
    
    def test_disabled_detector(self):
        """Test that disabled detectors are skipped"""
        pipeline = DetectionPipeline({})
        
        # Add enabled and disabled detectors
        enabled_detector = MockDetector('enabled', {'enabled': True}, [
            {'type': AnomalyTypes.SYS_BLACK, 'confidence': 0.8}
        ])
        disabled_detector = MockDetector('disabled', {'enabled': False}, [
            {'type': AnomalyTypes.SYS_WHITE, 'confidence': 0.9}
        ])
        
        pipeline.add_detector(enabled_detector)
        pipeline.add_detector(disabled_detector)
        
        # Process frame
        frame = self.create_test_frame()
        result = pipeline.process_frame(frame, 0, 0.0)
        
        # Should only have detection from enabled detector
        assert len(result.anomalies) == 1
        assert result.anomalies[0]['type'] == AnomalyTypes.SYS_BLACK
        
        # Check call counts
        assert enabled_detector.call_count == 1
        assert disabled_detector.call_count == 0
    
    def test_detector_error_handling(self):
        """Test error handling when detector fails"""
        pipeline = DetectionPipeline({})
        
        # Create detector that raises exception
        failing_detector = MockDetector('failing', {})
        failing_detector.detect = MagicMock(side_effect=Exception("Detector error"))
        
        working_detector = MockDetector('working', {}, [
            {'type': AnomalyTypes.SYS_BLACK, 'confidence': 0.8}
        ])
        
        pipeline.add_detector(failing_detector)
        pipeline.add_detector(working_detector)
        
        # Process frame - should not crash
        frame = self.create_test_frame()
        result = pipeline.process_frame(frame, 0, 0.0)
        
        # Should have detection from working detector only
        assert len(result.anomalies) == 1
        assert result.anomalies[0]['type'] == AnomalyTypes.SYS_BLACK
    
    def test_process_frame_sequence(self):
        """Test processing a sequence of frames"""
        pipeline = DetectionPipeline({})
        
        detector = MockDetector('test_detector', {}, [
            {'type': AnomalyTypes.SYS_BLACK, 'confidence': 0.8}
        ])
        pipeline.add_detector(detector)
        
        # Create frame sequence
        frames = [self.create_test_frame() for _ in range(5)]
        
        # Process sequence
        results = pipeline.process_frame_sequence(frames, start_timestamp=1.0, fps=10)
        
        # Check results
        assert len(results) == 5
        
        for i, result in enumerate(results):
            assert result.frame_idx == i
            assert result.timestamp == 1.0 + (i / 10)  # 1.0, 1.1, 1.2, etc.
            assert len(result.anomalies) == 1
        
        # Check that detector was called for each frame
        assert detector.call_count == 5
    
    def test_performance_monitoring(self):
        """Test performance monitoring and statistics"""
        pipeline = DetectionPipeline({'target_latency_ms': 5.0})
        
        # Add slow detector to trigger performance warning
        slow_detector = SlowDetector('slow_detector', {}, delay_ms=10.0)
        pipeline.add_detector(slow_detector)
        
        # Process frame
        frame = self.create_test_frame()
        result = pipeline.process_frame(frame, 0, 0.0)
        
        # Should exceed target latency
        assert result.processing_time_ms > 5.0
        
        # Get performance summary
        summary = pipeline.get_performance_summary()
        
        assert summary['total_frames_processed'] == 1
        assert summary['average_processing_time_ms'] > 5.0
        assert summary['target_latency_ms'] == 5.0
        assert summary['performance_ratio'] > 1.0  # Exceeded target
        assert 'slow_detector' in summary['detector_performance']
    
    def test_enable_disable_detectors(self):
        """Test enabling and disabling detectors"""
        pipeline = DetectionPipeline({})
        
        detector = MockDetector('test_detector', {'enabled': True})
        pipeline.add_detector(detector)
        
        # Initially enabled
        assert detector.is_enabled == True
        assert 'test_detector' in pipeline.get_enabled_detectors()
        
        # Disable detector
        pipeline.disable_detector('test_detector')
        assert detector.is_enabled == False
        assert 'test_detector' not in pipeline.get_enabled_detectors()
        
        # Re-enable detector
        pipeline.enable_detector('test_detector')
        assert detector.is_enabled == True
        assert 'test_detector' in pipeline.get_enabled_detectors()
    
    def test_reset_performance_stats(self):
        """Test resetting performance statistics"""
        pipeline = DetectionPipeline({})
        
        detector = MockDetector('test_detector', {})
        pipeline.add_detector(detector)
        
        # Process some frames
        for i in range(3):
            frame = self.create_test_frame()
            pipeline.process_frame(frame, i, i * 0.1)
        
        # Check initial stats
        assert pipeline.total_frames_processed == 3
        assert len(detector.processing_times) == 3
        
        # Reset stats
        pipeline.reset_performance_stats()
        
        # Check that stats were reset
        assert pipeline.total_frames_processed == 0
        assert pipeline.total_processing_time == 0.0
        assert len(detector.processing_times) == 0
    
    def test_clear_frame_history(self):
        """Test clearing frame history"""
        pipeline = DetectionPipeline({'frame_stack': 3})
        
        # Add frames to history
        for i in range(3):
            frame = self.create_test_frame()
            pipeline.update_frame_history(frame, i, i * 0.1)
        
        assert len(pipeline.frame_history) == 3
        
        # Clear history
        pipeline.clear_frame_history()
        
        assert len(pipeline.frame_history) == 0


class TestFactoryFunction:
    """Test cases for factory functions"""
    
    def test_create_detection_pipeline(self):
        """Test pipeline creation from configuration"""
        config = {
            'detect': {
                'frame_stack': 8,
                'preprocessing': {'normalize': True},
                'performance': {'target_latency_ms': 6.0}
            }
        }
        
        pipeline = create_detection_pipeline(config)
        
        assert isinstance(pipeline, DetectionPipeline)
        assert pipeline.frame_history.maxlen == 8
        assert pipeline.target_latency_ms == 6.0
        assert pipeline.preprocessing_config['normalize'] == True
    
    def test_create_pipeline_with_empty_config(self):
        """Test pipeline creation with minimal configuration"""
        config = {}
        
        pipeline = create_detection_pipeline(config)
        
        assert isinstance(pipeline, DetectionPipeline)
        # Should use defaults
        assert pipeline.frame_history.maxlen == 4  # Default frame_stack


if __name__ == "__main__":
    pytest.main([__file__])