"""
Tests for GADS detection event logging system
"""

import pytest
import tempfile
import os
import json
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from gads.detect.event_logger import (
    DetectionEvent, DetectionEventLogger, load_detection_events
)
from gads.detect.pipeline import DetectionResult
from gads import AnomalyTypes, Severity


class TestDetectionEvent:
    """Test cases for DetectionEvent class"""
    
    def test_event_creation(self):
        """Test basic event creation"""
        event = DetectionEvent(
            timestamp=1.5,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            confidence=0.95,
            severity=Severity.HIGH,
            frame_idx=90,
            detector_name='black_white_screen',
            metadata={'mean_luminance': 5.2},
            screenshot_path='screenshots/frame_090.png'
        )
        
        assert event.timestamp == 1.5
        assert event.anomaly_type == AnomalyTypes.SYS_BLACK
        assert event.confidence == 0.95
        assert event.severity == Severity.HIGH
        assert event.frame_idx == 90
        assert event.detector_name == 'black_white_screen'
        assert event.metadata['mean_luminance'] == 5.2
        assert event.screenshot_path == 'screenshots/frame_090.png'
        assert event.event_id is None
    
    def test_event_to_dict(self):
        """Test event serialization to dictionary"""
        event = DetectionEvent(
            timestamp=2.0,
            anomaly_type=AnomalyTypes.PERF_FREEZE,
            confidence=0.87,
            severity=Severity.MEDIUM,
            frame_idx=120,
            detector_name='frame_freeze',
            metadata={'ssim_score': 0.998},
            screenshot_path='screenshots/freeze.png'
        )
        event.event_id = 1
        
        event_dict = event.to_dict()
        
        assert event_dict['t'] == 2.0
        assert event_dict['type'] == AnomalyTypes.PERF_FREEZE
        assert event_dict['confidence'] == 0.87
        assert event_dict['severity'] == Severity.MEDIUM
        assert event_dict['frame_idx'] == 120
        assert event_dict['detector'] == 'frame_freeze'
        assert event_dict['metadata']['ssim_score'] == 0.998
        assert event_dict['screenshot'] == 'screenshots/freeze.png'
        assert event_dict['event_id'] == 1
    
    def test_event_to_json(self):
        """Test event serialization to JSON"""
        event = DetectionEvent(
            timestamp=1.0,
            anomaly_type=AnomalyTypes.SYS_WHITE,
            confidence=0.92,
            severity=Severity.LOW,
            frame_idx=60,
            detector_name='test_detector'
        )
        
        json_str = event.to_json()
        parsed = json.loads(json_str)
        
        assert parsed['t'] == 1.0
        assert parsed['type'] == AnomalyTypes.SYS_WHITE
        assert parsed['confidence'] == 0.92
        assert parsed['severity'] == Severity.LOW
        assert parsed['frame_idx'] == 60
        assert parsed['detector'] == 'test_detector'
    
    def test_event_from_dict(self):
        """Test event deserialization from dictionary"""
        event_dict = {
            't': 3.5,
            'type': AnomalyTypes.VIS_SCREEN_TEAR,
            'confidence': 0.78,
            'severity': Severity.HIGH,
            'frame_idx': 210,
            'detector': 'screen_tear',
            'metadata': {'tear_position_x': 150},
            'screenshot': 'screenshots/tear.png',
            'event_id': 5
        }
        
        event = DetectionEvent.from_dict(event_dict)
        
        assert event.timestamp == 3.5
        assert event.anomaly_type == AnomalyTypes.VIS_SCREEN_TEAR
        assert event.confidence == 0.78
        assert event.severity == Severity.HIGH
        assert event.frame_idx == 210
        assert event.detector_name == 'screen_tear'
        assert event.metadata['tear_position_x'] == 150
        assert event.screenshot_path == 'screenshots/tear.png'
        assert event.event_id == 5
    
    def test_event_repr(self):
        """Test event string representation"""
        event = DetectionEvent(
            timestamp=1.234,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            confidence=0.95,
            severity=Severity.HIGH,
            frame_idx=74,
            detector_name='test_detector'
        )
        
        repr_str = repr(event)
        assert 'SYS_BLACK' in repr_str
        assert '1.234' in repr_str
        assert '0.95' in repr_str
        assert 'test_detector' in repr_str


class TestDetectionEventLogger:
    """Test cases for DetectionEventLogger class"""
    
    def test_logger_initialization(self):
        """Test logger initialization"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=True)
            
            assert logger.output_file == Path(log_file)
            assert logger.save_screenshots == True
            assert len(logger.events) == 0
            assert logger.file_handle is not None
            assert logger.screenshot_dir.exists()
            
            logger.finalize()
            
            # Check that file was created and has header
            with open(log_file, 'r') as f:
                content = f.read()
                assert '# GADS Detection Event Log' in content
    
    def test_logger_without_screenshots(self):
        """Test logger initialization without screenshots"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            assert logger.save_screenshots == False
            # Screenshot directory should still be set but not necessarily created
            
            logger.finalize()
    
    def test_log_single_event(self):
        """Test logging a single event"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            event = DetectionEvent(
                timestamp=1.0,
                anomaly_type=AnomalyTypes.SYS_BLACK,
                confidence=0.95,
                severity=Severity.HIGH,
                frame_idx=60,
                detector_name='test_detector'
            )
            
            logger.log_event(event)
            
            assert len(logger.events) == 1
            assert logger.events[0].event_id == 1
            
            logger.finalize()
            
            # Check file content
            with open(log_file, 'r') as f:
                lines = f.readlines()
            
            # Find the event line (skip comments)
            event_lines = [line for line in lines if not line.startswith('#')]
            assert len(event_lines) == 1
            
            event_data = json.loads(event_lines[0])
            assert event_data['type'] == AnomalyTypes.SYS_BLACK
            assert event_data['event_id'] == 1
    
    def test_log_detection_result(self):
        """Test logging detection result with multiple anomalies"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            # Create detection result with multiple anomalies
            result = DetectionResult(
                frame_idx=100,
                timestamp=1.67,
                anomalies=[
                    {
                        'type': AnomalyTypes.SYS_BLACK,
                        'confidence': 0.95,
                        'severity': Severity.HIGH,
                        'detector': 'black_white_screen',
                        'metadata': {'mean_luminance': 2.1}
                    },
                    {
                        'type': AnomalyTypes.PERF_FREEZE,
                        'confidence': 0.87,
                        'severity': Severity.MEDIUM,
                        'detector': 'frame_freeze',
                        'metadata': {'ssim_score': 0.998}
                    }
                ],
                processing_time_ms=5.2,
                confidence_scores={},
                metadata={}
            )
            
            logger.log_detection_result(result)
            
            assert len(logger.events) == 2
            
            # Check that both events were logged correctly
            black_event = next(e for e in logger.events if e.anomaly_type == AnomalyTypes.SYS_BLACK)
            freeze_event = next(e for e in logger.events if e.anomaly_type == AnomalyTypes.PERF_FREEZE)
            
            assert black_event.confidence == 0.95
            assert black_event.detector_name == 'black_white_screen'
            assert freeze_event.confidence == 0.87
            assert freeze_event.detector_name == 'frame_freeze'
            
            logger.finalize()
    
    @patch('gads.detect.event_logger.Image')
    def test_save_screenshot(self, mock_image_class):
        """Test screenshot saving functionality"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=True)
            
            # Mock PIL Image
            mock_image = MagicMock()
            mock_image_class.fromarray.return_value = mock_image
            
            # Create test frame and event
            frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            event = DetectionEvent(
                timestamp=1.5,
                anomaly_type=AnomalyTypes.SYS_BLACK,
                confidence=0.95,
                severity=Severity.HIGH,
                frame_idx=90,
                detector_name='test_detector'
            )
            
            # Test screenshot saving
            screenshot_path = logger._save_screenshot(frame, event)
            
            assert screenshot_path is not None
            assert 'det_000090_1_500_SYS_BLACK.png' in screenshot_path
            
            # Check that PIL Image methods were called
            mock_image_class.fromarray.assert_called_once()
            mock_image.save.assert_called_once()
            
            logger.finalize()
    
    def test_get_events_filtering(self):
        """Test event filtering methods"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            # Add various events
            events = [
                DetectionEvent(1.0, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 60, 'detector1'),
                DetectionEvent(2.0, AnomalyTypes.SYS_BLACK, 0.85, Severity.MEDIUM, 120, 'detector1'),
                DetectionEvent(3.0, AnomalyTypes.PERF_FREEZE, 0.75, Severity.LOW, 180, 'detector2'),
                DetectionEvent(4.0, AnomalyTypes.SYS_WHITE, 0.90, Severity.HIGH, 240, 'detector3'),
            ]
            
            for event in events:
                logger.log_event(event, flush=False)
            
            # Test filtering by time range
            range_events = logger.get_events_in_range(1.5, 3.5)
            assert len(range_events) == 2
            assert range_events[0].timestamp == 2.0
            assert range_events[1].timestamp == 3.0
            
            # Test filtering by type
            black_events = logger.get_events_by_type(AnomalyTypes.SYS_BLACK)
            assert len(black_events) == 2
            
            # Test filtering by detector
            detector1_events = logger.get_events_by_detector('detector1')
            assert len(detector1_events) == 2
            
            # Test high confidence filtering
            high_conf_events = logger.get_high_confidence_events(0.9)
            assert len(high_conf_events) == 2  # 0.95 and 0.90
            
            logger.finalize()
    
    def test_advanced_filtering(self):
        """Test advanced event filtering"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            # Add test events
            events = [
                DetectionEvent(1.0, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 60, 'detector1'),
                DetectionEvent(2.0, AnomalyTypes.PERF_FREEZE, 0.85, Severity.MEDIUM, 120, 'detector2'),
                DetectionEvent(3.0, AnomalyTypes.SYS_BLACK, 0.75, Severity.LOW, 180, 'detector1'),
            ]
            
            for event in events:
                logger.log_event(event, flush=False)
            
            # Test combined filtering
            filtered = logger.filter_events(
                min_confidence=0.8,
                anomaly_types=[AnomalyTypes.SYS_BLACK, AnomalyTypes.PERF_FREEZE],
                detectors=['detector1', 'detector2'],
                time_range=(0.5, 2.5)
            )
            
            assert len(filtered) == 2  # Should match first two events
            assert filtered[0].confidence >= 0.8
            assert filtered[1].confidence >= 0.8
            
            logger.finalize()
    
    def test_detection_summary(self):
        """Test detection summary generation"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            # Add various events
            events = [
                DetectionEvent(1.0, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 60, 'detector1'),
                DetectionEvent(2.0, AnomalyTypes.SYS_BLACK, 0.85, Severity.MEDIUM, 120, 'detector1'),
                DetectionEvent(3.0, AnomalyTypes.PERF_FREEZE, 0.75, Severity.LOW, 180, 'detector2'),
            ]
            
            for event in events:
                logger.log_event(event, flush=False)
            
            summary = logger.get_detection_summary()
            
            assert summary['total_events'] == 3
            assert summary['time_range']['start'] == 1.0
            assert summary['time_range']['end'] == 3.0
            assert summary['time_range']['duration'] == 2.0
            assert summary['by_type'][AnomalyTypes.SYS_BLACK] == 2
            assert summary['by_type'][AnomalyTypes.PERF_FREEZE] == 1
            assert summary['by_detector']['detector1'] == 2
            assert summary['by_detector']['detector2'] == 1
            assert summary['by_severity'][Severity.HIGH] == 1
            assert summary['by_severity'][Severity.MEDIUM] == 1
            assert summary['by_severity'][Severity.LOW] == 1
            
            # Check confidence stats
            conf_stats = summary['confidence_stats']
            assert conf_stats['mean'] == (0.95 + 0.85 + 0.75) / 3
            assert conf_stats['min'] == 0.75
            assert conf_stats['max'] == 0.95
            assert conf_stats['high_confidence_count'] == 2  # >= 0.8
            
            logger.finalize()
    
    def test_export_csv(self):
        """Test CSV export functionality"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            csv_file = os.path.join(temp_dir, 'detections.csv')
            
            logger = DetectionEventLogger(log_file, save_screenshots=False)
            
            # Add test events
            events = [
                DetectionEvent(1.0, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 60, 'detector1'),
                DetectionEvent(2.0, AnomalyTypes.PERF_FREEZE, 0.85, Severity.MEDIUM, 120, 'detector2'),
            ]
            
            for event in events:
                logger.log_event(event, flush=False)
            
            # Export to CSV
            logger.export_events_csv(csv_file)
            
            # Check CSV file was created and has correct content
            assert os.path.exists(csv_file)
            
            with open(csv_file, 'r') as f:
                lines = f.readlines()
            
            assert len(lines) == 3  # Header + 2 events
            assert 'event_id,timestamp,frame_idx,anomaly_type' in lines[0]
            assert 'SYS_BLACK' in lines[1]
            assert 'PERF_FREEZE' in lines[2]
            
            logger.finalize()
    
    def test_context_manager(self):
        """Test using logger as context manager"""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, 'detections.jsonl')
            
            with DetectionEventLogger(log_file, save_screenshots=False) as logger:
                event = DetectionEvent(1.0, AnomalyTypes.SYS_BLACK, 0.95, Severity.HIGH, 60, 'test')
                logger.log_event(event)
                
                assert len(logger.events) == 1
            
            # File should be finalized automatically
            assert logger.file_handle is None


class TestLoadDetectionEvents:
    """Test cases for loading detection events from file"""
    
    def test_load_detection_events(self):
        """Test loading detection events from file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            # Write test data
            f.write('# Test detection event file\n')
            f.write('{"t": 1.0, "type": "SYS_BLACK", "confidence": 0.95, "severity": "high", "frame_idx": 60, "detector": "test", "event_id": 1}\n')
            f.write('{"t": 2.0, "type": "PERF_FREEZE", "confidence": 0.85, "severity": "med", "frame_idx": 120, "detector": "test2", "event_id": 2}\n')
            f.write('# Comment line\n')
            f.write('{"t": 3.0, "type": "SYS_WHITE", "confidence": 0.90, "severity": "low", "frame_idx": 180, "detector": "test3", "event_id": 3}\n')
            temp_path = f.name
        
        try:
            events = load_detection_events(temp_path)
            
            assert len(events) == 3
            
            assert events[0].timestamp == 1.0
            assert events[0].anomaly_type == "SYS_BLACK"
            assert events[0].confidence == 0.95
            assert events[0].event_id == 1
            
            assert events[1].timestamp == 2.0
            assert events[1].anomaly_type == "PERF_FREEZE"
            assert events[1].confidence == 0.85
            assert events[1].event_id == 2
            
            assert events[2].timestamp == 3.0
            assert events[2].anomaly_type == "SYS_WHITE"
            assert events[2].confidence == 0.90
            assert events[2].event_id == 3
            
        finally:
            os.unlink(temp_path)
    
    def test_load_empty_file(self):
        """Test loading empty detection events file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('# Empty file\n')
            temp_path = f.name
        
        try:
            events = load_detection_events(temp_path)
            assert len(events) == 0
            
        finally:
            os.unlink(temp_path)
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file"""
        with pytest.raises(Exception):
            load_detection_events('/path/that/does/not/exist.jsonl')


if __name__ == "__main__":
    pytest.main([__file__])