"""
Ground truth logging system for GADS

Handles logging of anomaly events with timestamp synchronization,
event validation, and JSONL output format for evaluation.
"""

import json
import time
from typing import Dict, Any, List, Optional, TextIO
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class GroundTruthEvent:
    """Represents a single ground truth anomaly event"""
    
    def __init__(self, timestamp: float, anomaly_type: str, severity: str, 
                 frame_idx: int, params: Optional[Dict[str, Any]] = None,
                 frame_start: Optional[int] = None, frame_end: Optional[int] = None):
        """
        Initialize ground truth event
        
        Args:
            timestamp: Event timestamp in seconds
            anomaly_type: Type of anomaly (from AnomalyTypes)
            severity: Severity level (low, med, high)
            frame_idx: Frame index where event occurred
            params: Additional parameters specific to the anomaly
            frame_start: Starting frame index for duration events
            frame_end: Ending frame index for duration events
        """
        self.timestamp = timestamp
        self.anomaly_type = anomaly_type
        self.severity = severity
        self.frame_idx = frame_idx
        self.params = params or {}
        self.frame_start = frame_start
        self.frame_end = frame_end
        self.event_id = None  # Will be set by logger
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary for JSON serialization"""
        event_dict = {
            "t": self.timestamp,
            "type": self.anomaly_type,
            "severity": self.severity,
            "frame_idx": self.frame_idx,
            "params": self.params
        }
        
        if self.frame_start is not None:
            event_dict["frame_start"] = self.frame_start
        
        if self.frame_end is not None:
            event_dict["frame_end"] = self.frame_end
        
        if self.event_id is not None:
            event_dict["event_id"] = self.event_id
        
        return event_dict
    
    def to_json(self) -> str:
        """Convert event to JSON string"""
        return json.dumps(self.to_dict(), separators=(',', ':'))
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GroundTruthEvent':
        """Create event from dictionary"""
        event = cls(
            timestamp=data["t"],
            anomaly_type=data["type"],
            severity=data["severity"],
            frame_idx=data["frame_idx"],
            params=data.get("params", {}),
            frame_start=data.get("frame_start"),
            frame_end=data.get("frame_end")
        )
        event.event_id = data.get("event_id")
        return event
    
    def __repr__(self) -> str:
        return f"GroundTruthEvent({self.anomaly_type}@{self.timestamp:.3f}s, frame={self.frame_idx})"


class GroundTruthLogger:
    """Manages ground truth event logging with JSONL output"""
    
    def __init__(self, output_file: str, fps: int = 60, 
                 start_time: Optional[float] = None):
        """
        Initialize ground truth logger
        
        Args:
            output_file: Path to output JSONL file
            fps: Frame rate for timestamp calculations
            start_time: Start time for timestamp calculations (defaults to current time)
        """
        self.output_file = Path(output_file)
        self.fps = fps
        self.start_time = start_time or time.time()
        self.events: List[GroundTruthEvent] = []
        self.file_handle: Optional[TextIO] = None
        self.event_counter = 0
        
        # Create output directory if it doesn't exist
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Open file for writing
        self._open_file()
        
        logger.info(f"Initialized ground truth logger: {self.output_file}")
    
    def _open_file(self):
        """Open output file for writing"""
        try:
            self.file_handle = open(self.output_file, 'w', encoding='utf-8')
            
            # Write metadata header as comment
            metadata = {
                "created_at": datetime.now().isoformat(),
                "fps": self.fps,
                "start_time": self.start_time,
                "format": "JSONL - one event per line"
            }
            self.file_handle.write(f"# GADS Ground Truth Log\n")
            self.file_handle.write(f"# {json.dumps(metadata)}\n")
            self.file_handle.flush()
            
        except Exception as e:
            logger.error(f"Failed to open ground truth file: {e}")
            raise
    
    def _close_file(self):
        """Close output file"""
        if self.file_handle:
            self.file_handle.close()
            self.file_handle = None
    
    def frame_to_timestamp(self, frame_idx: int) -> float:
        """Convert frame index to timestamp"""
        return frame_idx / self.fps
    
    def timestamp_to_frame(self, timestamp: float) -> int:
        """Convert timestamp to frame index"""
        return int(timestamp * self.fps)
    
    def log_event(self, event: GroundTruthEvent, flush: bool = True):
        """
        Log a single ground truth event
        
        Args:
            event: GroundTruthEvent to log
            flush: Whether to flush file buffer immediately
        """
        if not self.file_handle:
            logger.error("Ground truth logger file not open")
            return
        
        # Assign event ID
        self.event_counter += 1
        event.event_id = self.event_counter
        
        # Add to internal list
        self.events.append(event)
        
        # Write to file
        try:
            self.file_handle.write(event.to_json() + '\n')
            if flush:
                self.file_handle.flush()
            
            logger.debug(f"Logged ground truth event: {event}")
            
        except Exception as e:
            logger.error(f"Failed to write ground truth event: {e}")
    
    def log_event_dict(self, event_dict: Dict[str, Any], flush: bool = True):
        """
        Log event from dictionary
        
        Args:
            event_dict: Event data as dictionary
            flush: Whether to flush file buffer immediately
        """
        event = GroundTruthEvent.from_dict(event_dict)
        self.log_event(event, flush)
    
    def log_frame_events(self, events: List[Dict[str, Any]], frame_idx: int, 
                        timestamp: Optional[float] = None, flush: bool = True):
        """
        Log multiple events for a single frame
        
        Args:
            events: List of event dictionaries
            frame_idx: Current frame index
            timestamp: Event timestamp (calculated from frame_idx if None)
            flush: Whether to flush file buffer immediately
        """
        if timestamp is None:
            timestamp = self.frame_to_timestamp(frame_idx)
        
        for event_dict in events:
            # Ensure frame_idx and timestamp are set
            event_dict['frame_idx'] = frame_idx
            event_dict['t'] = timestamp
            
            self.log_event_dict(event_dict, flush=False)
        
        if flush and self.file_handle:
            self.file_handle.flush()
    
    def log_duration_event(self, anomaly_type: str, severity: str, 
                          start_frame: int, end_frame: int, 
                          params: Optional[Dict[str, Any]] = None):
        """
        Log an event that spans multiple frames
        
        Args:
            anomaly_type: Type of anomaly
            severity: Severity level
            start_frame: Starting frame index
            end_frame: Ending frame index
            params: Additional parameters
        """
        start_timestamp = self.frame_to_timestamp(start_frame)
        
        event = GroundTruthEvent(
            timestamp=start_timestamp,
            anomaly_type=anomaly_type,
            severity=severity,
            frame_idx=start_frame,
            params=params,
            frame_start=start_frame,
            frame_end=end_frame
        )
        
        self.log_event(event)
    
    def get_events_in_range(self, start_time: float, end_time: float) -> List[GroundTruthEvent]:
        """
        Get events within a time range
        
        Args:
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            List of events in the time range
        """
        return [event for event in self.events 
                if start_time <= event.timestamp <= end_time]
    
    def get_events_by_type(self, anomaly_type: str) -> List[GroundTruthEvent]:
        """
        Get events of a specific type
        
        Args:
            anomaly_type: Anomaly type to filter by
            
        Returns:
            List of events of the specified type
        """
        return [event for event in self.events 
                if event.anomaly_type == anomaly_type]
    
    def get_event_count(self) -> int:
        """Get total number of logged events"""
        return len(self.events)
    
    def get_event_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of logged events
        
        Returns:
            Dictionary with event statistics
        """
        if not self.events:
            return {"total_events": 0}
        
        # Count by type
        type_counts = {}
        severity_counts = {}
        
        for event in self.events:
            type_counts[event.anomaly_type] = type_counts.get(event.anomaly_type, 0) + 1
            severity_counts[event.severity] = severity_counts.get(event.severity, 0) + 1
        
        # Time range
        timestamps = [event.timestamp for event in self.events]
        
        return {
            "total_events": len(self.events),
            "time_range": {
                "start": min(timestamps),
                "end": max(timestamps),
                "duration": max(timestamps) - min(timestamps)
            },
            "by_type": type_counts,
            "by_severity": severity_counts
        }
    
    def validate_events(self) -> List[str]:
        """
        Validate logged events for consistency
        
        Returns:
            List of validation error messages (empty if all valid)
        """
        errors = []
        
        for i, event in enumerate(self.events):
            # Check required fields
            if not event.anomaly_type:
                errors.append(f"Event {i}: Missing anomaly type")
            
            if not event.severity:
                errors.append(f"Event {i}: Missing severity")
            
            if event.timestamp < 0:
                errors.append(f"Event {i}: Negative timestamp")
            
            if event.frame_idx < 0:
                errors.append(f"Event {i}: Negative frame index")
            
            # Check frame range consistency
            if event.frame_start is not None and event.frame_end is not None:
                if event.frame_start > event.frame_end:
                    errors.append(f"Event {i}: Start frame > end frame")
                
                if event.frame_idx < event.frame_start or event.frame_idx > event.frame_end:
                    errors.append(f"Event {i}: Frame index outside start/end range")
        
        # Check temporal ordering
        timestamps = [event.timestamp for event in self.events]
        if timestamps != sorted(timestamps):
            errors.append("Events are not in chronological order")
        
        return errors
    
    def finalize(self):
        """Finalize logging and close file"""
        if self.file_handle:
            # Write summary as final comment
            summary = self.get_event_summary()
            self.file_handle.write(f"# Final summary: {json.dumps(summary)}\n")
            
            self._close_file()
            logger.info(f"Finalized ground truth log with {len(self.events)} events")
        
        # Validate events
        validation_errors = self.validate_events()
        if validation_errors:
            logger.warning(f"Ground truth validation errors: {validation_errors}")
        else:
            logger.info("Ground truth validation passed")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.finalize()


def load_ground_truth(file_path: str) -> List[GroundTruthEvent]:
    """
    Load ground truth events from JSONL file
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of GroundTruthEvent objects
    """
    events = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                
                # Skip comments and empty lines
                if not line or line.startswith('#'):
                    continue
                
                try:
                    event_dict = json.loads(line)
                    event = GroundTruthEvent.from_dict(event_dict)
                    events.append(event)
                    
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON on line {line_num}: {e}")
                except Exception as e:
                    logger.error(f"Error parsing event on line {line_num}: {e}")
        
        logger.info(f"Loaded {len(events)} ground truth events from {file_path}")
        
    except Exception as e:
        logger.error(f"Failed to load ground truth file: {e}")
        raise
    
    return events