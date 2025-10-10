"""
Detection event logging system for GADS

Handles logging of detection results with timestamps, confidence scores,
and metadata for evaluation and analysis.
"""

import json
import time
import logging
import numpy as np
from typing import Dict, Any, List, Optional, TextIO
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

from gads.detect.pipeline import DetectionResult

logger = logging.getLogger(__name__)


class DetectionEvent:
    """Represents a single detection event"""
    
    def __init__(self, timestamp: float, anomaly_type: str, confidence: float,
                 severity: str, frame_idx: int, detector_name: str,
                 metadata: Optional[Dict[str, Any]] = None,
                 screenshot_path: Optional[str] = None):
        """
        Initialize detection event
        
        Args:
            timestamp: Event timestamp in seconds
            anomaly_type: Type of detected anomaly
            confidence: Detection confidence score (0.0 to 1.0)
            severity: Severity level (low, med, high)
            frame_idx: Frame index where anomaly was detected
            detector_name: Name of detector that found the anomaly
            metadata: Additional detection metadata
            screenshot_path: Path to screenshot if saved
        """
        self.timestamp = timestamp
        self.anomaly_type = anomaly_type
        self.confidence = confidence
        self.severity = severity
        self.frame_idx = frame_idx
        self.detector_name = detector_name
        self.metadata = metadata or {}
        self.screenshot_path = screenshot_path
        self.event_id = None  # Will be set by logger
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary for JSON serialization"""
        event_dict = {
            "t": self.timestamp,
            "type": self.anomaly_type,
            "confidence": self.confidence,
            "severity": self.severity,
            "frame_idx": self.frame_idx,
            "detector": self.detector_name,
            "metadata": self.metadata
        }
        
        if self.screenshot_path:
            event_dict["screenshot"] = self.screenshot_path
        
        if self.event_id is not None:
            event_dict["event_id"] = self.event_id
        
        return event_dict
    
    def to_json(self) -> str:
        """Convert event to JSON string"""
        return json.dumps(self.to_dict(), separators=(',', ':'))
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DetectionEvent':
        """Create event from dictionary"""
        event = cls(
            timestamp=data["t"],
            anomaly_type=data["type"],
            confidence=data["confidence"],
            severity=data["severity"],
            frame_idx=data["frame_idx"],
            detector_name=data["detector"],
            metadata=data.get("metadata", {}),
            screenshot_path=data.get("screenshot")
        )
        event.event_id = data.get("event_id")
        return event
    
    def __repr__(self) -> str:
        return (f"DetectionEvent({self.anomaly_type}@{self.timestamp:.3f}s, "
                f"conf={self.confidence:.2f}, detector={self.detector_name})")


class DetectionEventLogger:
    """Manages detection event logging with JSONL output"""
    
    def __init__(self, output_file: str, save_screenshots: bool = True,
                 screenshot_dir: Optional[str] = None):
        """
        Initialize detection event logger
        
        Args:
            output_file: Path to output JSONL file
            save_screenshots: Whether to save screenshots on detection
            screenshot_dir: Directory for screenshots (auto-created if None)
        """
        self.output_file = Path(output_file)
        self.save_screenshots = save_screenshots
        self.events: List[DetectionEvent] = []
        self.file_handle: Optional[TextIO] = None
        self.event_counter = 0
        
        # Setup screenshot directory
        if screenshot_dir:
            self.screenshot_dir = Path(screenshot_dir)
        else:
            self.screenshot_dir = self.output_file.parent / 'detection_screenshots'
        
        if self.save_screenshots:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        
        # Create output directory if it doesn't exist
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Open file for writing
        self._open_file()
        
        logger.info(f"Initialized detection event logger: {self.output_file}")
        if self.save_screenshots:
            logger.info(f"Screenshots will be saved to: {self.screenshot_dir}")
    
    def _open_file(self):
        """Open output file for writing"""
        try:
            self.file_handle = open(self.output_file, 'w', encoding='utf-8')
            
            # Write metadata header as comment
            metadata = {
                "created_at": datetime.now().isoformat(),
                "format": "JSONL - one detection event per line",
                "save_screenshots": self.save_screenshots,
                "screenshot_dir": str(self.screenshot_dir) if self.save_screenshots else None
            }
            self.file_handle.write(f"# GADS Detection Event Log\n")
            self.file_handle.write(f"# {json.dumps(metadata)}\n")
            self.file_handle.flush()
            
        except Exception as e:
            logger.error(f"Failed to open detection event file: {e}")
            raise
    
    def _close_file(self):
        """Close output file"""
        if self.file_handle:
            self.file_handle.close()
            self.file_handle = None
    
    def _save_screenshot(self, frame: np.ndarray, event: DetectionEvent) -> Optional[str]:
        """
        Save screenshot for detection event
        
        Args:
            frame: Frame array to save
            event: Detection event
            
        Returns:
            Screenshot file path if saved, None otherwise
        """
        if not self.save_screenshots:
            return None
        
        try:
            import numpy as np
            from PIL import Image
            
            # Generate screenshot filename
            timestamp_str = f"{event.timestamp:.3f}".replace('.', '_')
            filename = f"det_{event.frame_idx:06d}_{timestamp_str}_{event.anomaly_type}.png"
            screenshot_path = self.screenshot_dir / filename
            
            # Convert numpy array to PIL Image and save
            if isinstance(frame, np.ndarray):
                if frame.dtype != np.uint8:
                    frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
                
                image = Image.fromarray(frame, 'RGB')
                image.save(screenshot_path, 'PNG')
                
                logger.debug(f"Saved detection screenshot: {filename}")
                return str(screenshot_path.relative_to(self.output_file.parent))
            
        except Exception as e:
            logger.error(f"Failed to save screenshot: {e}")
        
        return None
    
    def log_detection_result(self, result: DetectionResult, frame: Optional[np.ndarray] = None,
                           flush: bool = True):
        """
        Log detection result with all anomalies
        
        Args:
            result: DetectionResult from pipeline
            frame: Optional frame for screenshot saving
            flush: Whether to flush file buffer immediately
        """
        for anomaly in result.anomalies:
            # Create detection event
            event = DetectionEvent(
                timestamp=result.timestamp,
                anomaly_type=anomaly['type'],
                confidence=anomaly.get('confidence', 0.0),
                severity=anomaly.get('severity', 'unknown'),
                frame_idx=result.frame_idx,
                detector_name=anomaly.get('detector', 'unknown'),
                metadata=anomaly.get('metadata', {})
            )
            
            # Save screenshot if frame provided
            if frame is not None:
                screenshot_path = self._save_screenshot(frame, event)
                event.screenshot_path = screenshot_path
            
            # Log the event
            self.log_event(event, flush=False)
        
        if flush and self.file_handle:
            self.file_handle.flush()
    
    def log_event(self, event: DetectionEvent, flush: bool = True):
        """
        Log a single detection event
        
        Args:
            event: DetectionEvent to log
            flush: Whether to flush file buffer immediately
        """
        if not self.file_handle:
            logger.error("Detection event logger file not open")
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
            
            logger.debug(f"Logged detection event: {event}")
            
        except Exception as e:
            logger.error(f"Failed to write detection event: {e}")
    
    def get_events_in_range(self, start_time: float, end_time: float) -> List[DetectionEvent]:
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
    
    def get_events_by_type(self, anomaly_type: str) -> List[DetectionEvent]:
        """
        Get events of a specific type
        
        Args:
            anomaly_type: Anomaly type to filter by
            
        Returns:
            List of events of the specified type
        """
        return [event for event in self.events 
                if event.anomaly_type == anomaly_type]
    
    def get_events_by_detector(self, detector_name: str) -> List[DetectionEvent]:
        """
        Get events from a specific detector
        
        Args:
            detector_name: Detector name to filter by
            
        Returns:
            List of events from the specified detector
        """
        return [event for event in self.events 
                if event.detector_name == detector_name]
    
    def get_high_confidence_events(self, min_confidence: float = 0.8) -> List[DetectionEvent]:
        """
        Get events with high confidence scores
        
        Args:
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of high-confidence events
        """
        return [event for event in self.events 
                if event.confidence >= min_confidence]
    
    def get_event_count(self) -> int:
        """Get total number of logged events"""
        return len(self.events)
    
    def get_detection_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of detection events
        
        Returns:
            Dictionary with detection statistics
        """
        if not self.events:
            return {"total_events": 0}
        
        # Count by type
        type_counts = {}
        detector_counts = {}
        severity_counts = {}
        
        confidences = []
        
        for event in self.events:
            type_counts[event.anomaly_type] = type_counts.get(event.anomaly_type, 0) + 1
            detector_counts[event.detector_name] = detector_counts.get(event.detector_name, 0) + 1
            severity_counts[event.severity] = severity_counts.get(event.severity, 0) + 1
            confidences.append(event.confidence)
        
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
            "by_detector": detector_counts,
            "by_severity": severity_counts,
            "confidence_stats": {
                "mean": sum(confidences) / len(confidences),
                "min": min(confidences),
                "max": max(confidences),
                "high_confidence_count": len([c for c in confidences if c >= 0.8])
            }
        }
    
    def filter_events(self, min_confidence: Optional[float] = None,
                     anomaly_types: Optional[List[str]] = None,
                     detectors: Optional[List[str]] = None,
                     time_range: Optional[tuple] = None) -> List[DetectionEvent]:
        """
        Filter events by multiple criteria
        
        Args:
            min_confidence: Minimum confidence threshold
            anomaly_types: List of anomaly types to include
            detectors: List of detector names to include
            time_range: Tuple of (start_time, end_time)
            
        Returns:
            List of filtered events
        """
        filtered_events = self.events.copy()
        
        if min_confidence is not None:
            filtered_events = [e for e in filtered_events if e.confidence >= min_confidence]
        
        if anomaly_types is not None:
            filtered_events = [e for e in filtered_events if e.anomaly_type in anomaly_types]
        
        if detectors is not None:
            filtered_events = [e for e in filtered_events if e.detector_name in detectors]
        
        if time_range is not None:
            start_time, end_time = time_range
            filtered_events = [e for e in filtered_events 
                             if start_time <= e.timestamp <= end_time]
        
        return filtered_events
    
    def export_events_csv(self, csv_file: str, filtered_events: Optional[List[DetectionEvent]] = None):
        """
        Export events to CSV format
        
        Args:
            csv_file: Output CSV file path
            filtered_events: Optional list of events to export (uses all if None)
        """
        import csv
        
        events_to_export = filtered_events if filtered_events is not None else self.events
        
        if not events_to_export:
            logger.warning("No events to export")
            return
        
        try:
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Write header
                writer.writerow([
                    'event_id', 'timestamp', 'frame_idx', 'anomaly_type', 
                    'confidence', 'severity', 'detector', 'screenshot_path'
                ])
                
                # Write events
                for event in events_to_export:
                    writer.writerow([
                        event.event_id,
                        event.timestamp,
                        event.frame_idx,
                        event.anomaly_type,
                        event.confidence,
                        event.severity,
                        event.detector_name,
                        event.screenshot_path or ''
                    ])
            
            logger.info(f"Exported {len(events_to_export)} events to {csv_file}")
            
        except Exception as e:
            logger.error(f"Failed to export events to CSV: {e}")
    
    def finalize(self):
        """Finalize logging and close file"""
        if self.file_handle:
            # Write summary as final comment
            summary = self.get_detection_summary()
            self.file_handle.write(f"# Final summary: {json.dumps(summary)}\n")
            
            self._close_file()
            logger.info(f"Finalized detection event log with {len(self.events)} events")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.finalize()


def load_detection_events(file_path: str) -> List[DetectionEvent]:
    """
    Load detection events from JSONL file
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of DetectionEvent objects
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
                    event = DetectionEvent.from_dict(event_dict)
                    events.append(event)
                    
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON on line {line_num}: {e}")
                except Exception as e:
                    logger.error(f"Error parsing event on line {line_num}: {e}")
        
        logger.info(f"Loaded {len(events)} detection events from {file_path}")
        
    except Exception as e:
        logger.error(f"Failed to load detection events file: {e}")
        raise
    
    return events