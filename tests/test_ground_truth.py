"""
Tests for GADS ground truth logging system
"""

import pytest
import tempfile
import os
import json
from pathlib import Path

from gads.gen.ground_truth import (
    GroundTruthEvent, GroundTruthLogger, load_ground_truth
)
from gads import AnomalyTypes, Severity


class TestGroundTruthEvent:
    """Test cases for GroundTruthEvent class"""
    
    def test_event_creation(self):
        """Test basic event creation"""
        event = GroundTruthEvent(
            timestamp=1.5,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            severity=Severity.HIGH,
            frame_idx=90,
            params={'test_param': 'test_value'}
        )
        
        assert event.timestamp == 1.5
        assert event.anomaly_type == AnomalyTypes.SYS_BLACK
        assert event.severity == Severity.HIGH
        assert event.frame_idx == 90
        assert event.params['test_param'] == 'test_value'
        assert event.event_id is None
    
    def test_event_to_dict(self):
        """Test event serialization to dictionary"""
        event = GroundTruthEvent(
            timestamp=2.0,
            anomaly_type=AnomalyTypes.PERF_FREEZE,
            severity=Severity.MEDIUM,
            frame_idx=120,
            params={'duration': 1.0},
            frame_start=120,
            frame_end=180
        )
        event.event_id = 1
        
        event_dict = event.to_dict()
        
        assert event_dict['t'] == 2.0
        assert event_dict['type'] == AnomalyTypes.PERF_FREEZE
        assert event_dict['severity'] == Severity.MEDIUM
        assert event_dict['frame_idx'] == 120
        assert event_dict['params']['duration'] == 1.0
        assert event_dict['frame_start'] == 120
        assert event_dict['frame_end'] == 180
        assert event_dict['event_id'] == 1
    
    def test_event_to_json(self):
        """Test event serialization to JSON"""
        event = GroundTruthEvent(
            timestamp=1.0,
            anomaly_type=AnomalyTypes.SYS_WHITE,
            severity=Severity.LOW,
            frame_idx=60
        )
        
        json_str = event.to_json()
        parsed = json.loads(json_str)
        
        assert parsed['t'] == 1.0
        assert parsed['type'] == AnomalyTypes.SYS_WHITE
        assert parsed['severity'] == Severity.LOW
        assert parsed['frame_idx'] == 60
    
    def test_event_from_dict(self):
        """Test event deserialization from dictionary"""
        event_dict = {
            't': 3.5,
            'type': AnomalyTypes.VIS_SCREEN_TEAR,
            'severity': Severity.HIGH,
            'frame_idx': 210,
            'params': {'tear_position': 0.3},
            'event_id': 5
        }
        
        event = GroundTruthEvent.from_dict(event_dict)
        
        assert event.timestamp == 3.5
        assert event.anomaly_type == AnomalyTypes.VIS_SCREEN_TEAR
        assert event.severity == Severity.HIGH
        assert event.frame_idx == 210
        assert event.params['tear_position'] == 0.3
        assert event.event_id == 5
    
    def test_event_repr(self):
        """Test event string representation"""
        event = GroundTruthEvent(
            timestamp=1.234,
            anomaly_type=AnomalyTypes.SYS_BLACK,
            severity=Severity.HIGH,
            frame_idx=74
        )
        
        repr_str = repr(event)
        assert 'SYS_BLACK' in repr_str
        assert '1.234' in repr_str
        assert '74' in repr_str


class TestGroundTruthLogger:
    """Test cases for GroundTruthLogger class"""
    
    def test_logger_initialization(self):
        """Test logger initialization"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=30)
            
            assert logger.output_file == Path(temp_path)
            assert logger.fps == 30
            assert len(logger.events) == 0
            assert logger.file_handle is not None
            
            logger.finalize()
            
            # Check that file was created and has header
            with open(temp_path, 'r') as f:
                content = f.read()
                assert '# GADS Ground Truth Log' in content
                
        finally:
            os.unlink(temp_path)
    
    def test_frame_timestamp_conversion(self):
        """Test frame index to timestamp conversion"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            # Test frame to timestamp
            assert logger.frame_to_timestamp(0) == 0.0
            assert logger.frame_to_timestamp(60) == 1.0
            assert logger.frame_to_timestamp(90) == 1.5
            
            # Test timestamp to frame
            assert logger.timestamp_to_frame(0.0) == 0
            assert logger.timestamp_to_frame(1.0) == 60
            assert logger.timestamp_to_frame(1.5) == 90
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_log_single_event(self):
        """Test logging a single event"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            event = GroundTruthEvent(
                timestamp=1.0,
                anomaly_type=AnomalyTypes.SYS_BLACK,
                severity=Severity.HIGH,
                frame_idx=60
            )
            
            logger.log_event(event)
            
            assert len(logger.events) == 1
            assert logger.events[0].event_id == 1
            
            logger.finalize()
            
            # Check file content
            with open(temp_path, 'r') as f:
                lines = f.readlines()
                
            # Find the event line (skip comments)
            event_lines = [line for line in lines if not line.startswith('#')]
            assert len(event_lines) == 1
            
            event_data = json.loads(event_lines[0])
            assert event_data['type'] == AnomalyTypes.SYS_BLACK
            assert event_data['event_id'] == 1
            
        finally:
            os.unlink(temp_path)
    
    def test_log_multiple_events(self):
        """Test logging multiple events"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=30)
            
            # Log multiple events
            events = [
                {'t': 1.0, 'type': AnomalyTypes.SYS_BLACK, 'severity': Severity.HIGH, 'frame_idx': 30, 'params': {}},
                {'t': 2.0, 'type': AnomalyTypes.PERF_FREEZE, 'severity': Severity.MEDIUM, 'frame_idx': 60, 'params': {}},
                {'t': 3.0, 'type': AnomalyTypes.SYS_WHITE, 'severity': Severity.LOW, 'frame_idx': 90, 'params': {}}
            ]
            
            for event_dict in events:
                logger.log_event_dict(event_dict)
            
            assert len(logger.events) == 3
            assert logger.events[0].event_id == 1
            assert logger.events[1].event_id == 2
            assert logger.events[2].event_id == 3
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_log_frame_events(self):
        """Test logging multiple events for a single frame"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            frame_events = [
                {'type': AnomalyTypes.SYS_BLACK, 'severity': Severity.HIGH, 'params': {}},
                {'type': AnomalyTypes.VIS_ARTIFACT, 'severity': Severity.LOW, 'params': {'quality': 10}}
            ]
            
            logger.log_frame_events(frame_events, frame_idx=120, timestamp=2.0)
            
            assert len(logger.events) == 2
            
            # Both events should have same frame_idx and timestamp
            for event in logger.events:
                assert event.frame_idx == 120
                assert event.timestamp == 2.0
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_log_duration_event(self):
        """Test logging duration-based events"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            logger.log_duration_event(
                anomaly_type=AnomalyTypes.PERF_FREEZE,
                severity=Severity.MEDIUM,
                start_frame=60,
                end_frame=120,
                params={'freeze_duration': 1.0}
            )
            
            assert len(logger.events) == 1
            event = logger.events[0]
            
            assert event.frame_start == 60
            assert event.frame_end == 120
            assert event.timestamp == 1.0  # 60/60 fps
            assert event.params['freeze_duration'] == 1.0
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_get_events_in_range(self):
        """Test filtering events by time range"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            # Add events at different times
            events = [
                GroundTruthEvent(0.5, AnomalyTypes.SYS_BLACK, Severity.HIGH, 30),
                GroundTruthEvent(1.5, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, 90),
                GroundTruthEvent(2.5, AnomalyTypes.SYS_WHITE, Severity.LOW, 150),
                GroundTruthEvent(3.5, AnomalyTypes.VIS_ARTIFACT, Severity.HIGH, 210)
            ]
            
            for event in events:
                logger.log_event(event)
            
            # Test range filtering
            range_events = logger.get_events_in_range(1.0, 3.0)
            assert len(range_events) == 2
            assert range_events[0].timestamp == 1.5
            assert range_events[1].timestamp == 2.5
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_get_events_by_type(self):
        """Test filtering events by type"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            # Add events of different types
            events = [
                GroundTruthEvent(1.0, AnomalyTypes.SYS_BLACK, Severity.HIGH, 60),
                GroundTruthEvent(2.0, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, 120),
                GroundTruthEvent(3.0, AnomalyTypes.SYS_BLACK, Severity.LOW, 180),
            ]
            
            for event in events:
                logger.log_event(event)
            
            # Test type filtering
            black_events = logger.get_events_by_type(AnomalyTypes.SYS_BLACK)
            assert len(black_events) == 2
            
            freeze_events = logger.get_events_by_type(AnomalyTypes.PERF_FREEZE)
            assert len(freeze_events) == 1
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_event_summary(self):
        """Test event summary generation"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            # Add various events
            events = [
                GroundTruthEvent(1.0, AnomalyTypes.SYS_BLACK, Severity.HIGH, 60),
                GroundTruthEvent(2.0, AnomalyTypes.SYS_BLACK, Severity.MEDIUM, 120),
                GroundTruthEvent(3.0, AnomalyTypes.PERF_FREEZE, Severity.LOW, 180),
            ]
            
            for event in events:
                logger.log_event(event)
            
            summary = logger.get_event_summary()
            
            assert summary['total_events'] == 3
            assert summary['time_range']['start'] == 1.0
            assert summary['time_range']['end'] == 3.0
            assert summary['time_range']['duration'] == 2.0
            assert summary['by_type'][AnomalyTypes.SYS_BLACK] == 2
            assert summary['by_type'][AnomalyTypes.PERF_FREEZE] == 1
            assert summary['by_severity'][Severity.HIGH] == 1
            assert summary['by_severity'][Severity.MEDIUM] == 1
            assert summary['by_severity'][Severity.LOW] == 1
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_event_validation(self):
        """Test event validation"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            logger = GroundTruthLogger(temp_path, fps=60)
            
            # Add valid events
            valid_event = GroundTruthEvent(1.0, AnomalyTypes.SYS_BLACK, Severity.HIGH, 60)
            logger.log_event(valid_event)
            
            # Add invalid events
            invalid_event1 = GroundTruthEvent(-1.0, AnomalyTypes.SYS_WHITE, Severity.LOW, -30)  # Negative values
            logger.log_event(invalid_event1)
            
            invalid_event2 = GroundTruthEvent(2.0, "", "", 120)  # Empty strings
            logger.log_event(invalid_event2)
            
            # Add event with invalid frame range
            invalid_event3 = GroundTruthEvent(3.0, AnomalyTypes.PERF_FREEZE, Severity.MEDIUM, 200, 
                                            frame_start=250, frame_end=180)  # start > end
            logger.log_event(invalid_event3)
            
            errors = logger.validate_events()
            
            # Should have multiple validation errors
            assert len(errors) > 0
            assert any('Negative timestamp' in error for error in errors)
            assert any('Negative frame index' in error for error in errors)
            assert any('Missing anomaly type' in error for error in errors)
            assert any('Start frame > end frame' in error for error in errors)
            
            logger.finalize()
            
        finally:
            os.unlink(temp_path)
    
    def test_context_manager(self):
        """Test using logger as context manager"""
        with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
            temp_path = f.name
        
        try:
            with GroundTruthLogger(temp_path, fps=60) as logger:
                event = GroundTruthEvent(1.0, AnomalyTypes.SYS_BLACK, Severity.HIGH, 60)
                logger.log_event(event)
                
                assert len(logger.events) == 1
            
            # File should be finalized automatically
            assert logger.file_handle is None
            
        finally:
            os.unlink(temp_path)


class TestGroundTruthLoading:
    """Test cases for ground truth file loading"""
    
    def test_load_ground_truth(self):
        """Test loading ground truth from file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            # Write test data
            f.write('# Test ground truth file\n')
            f.write('{"t": 1.0, "type": "SYS_BLACK", "severity": "high", "frame_idx": 60, "params": {}, "event_id": 1}\n')
            f.write('{"t": 2.0, "type": "PERF_FREEZE", "severity": "med", "frame_idx": 120, "params": {"duration": 1.0}, "event_id": 2}\n')
            f.write('# Comment line\n')
            f.write('{"t": 3.0, "type": "SYS_WHITE", "severity": "low", "frame_idx": 180, "params": {}, "event_id": 3}\n')
            temp_path = f.name
        
        try:
            events = load_ground_truth(temp_path)
            
            assert len(events) == 3
            
            assert events[0].timestamp == 1.0
            assert events[0].anomaly_type == "SYS_BLACK"
            assert events[0].severity == "high"
            assert events[0].event_id == 1
            
            assert events[1].timestamp == 2.0
            assert events[1].anomaly_type == "PERF_FREEZE"
            assert events[1].params["duration"] == 1.0
            assert events[1].event_id == 2
            
            assert events[2].timestamp == 3.0
            assert events[2].anomaly_type == "SYS_WHITE"
            assert events[2].event_id == 3
            
        finally:
            os.unlink(temp_path)
    
    def test_load_empty_file(self):
        """Test loading empty ground truth file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('# Empty file\n')
            temp_path = f.name
        
        try:
            events = load_ground_truth(temp_path)
            assert len(events) == 0
            
        finally:
            os.unlink(temp_path)
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file"""
        with pytest.raises(Exception):
            load_ground_truth('/path/that/does/not/exist.jsonl')


if __name__ == "__main__":
    pytest.main([__file__])