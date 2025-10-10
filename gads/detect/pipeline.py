"""
Detection pipeline foundation for GADS

Core framework for processing frames and detecting anomalies using
heuristic algorithms and optional ML models with performance monitoring.
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple, Callable
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections import deque
import threading

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Result of anomaly detection for a single frame"""
    frame_idx: int
    timestamp: float
    anomalies: List[Dict[str, Any]]
    processing_time_ms: float
    confidence_scores: Dict[str, float]
    metadata: Dict[str, Any]


@dataclass
class FrameBuffer:
    """Buffer for storing frame history"""
    frame: np.ndarray
    frame_idx: int
    timestamp: float
    metadata: Dict[str, Any]


class BaseDetector(ABC):
    """Base class for anomaly detectors"""
    
    def __init__(self, detector_name: str, config: Dict[str, Any]):
        """
        Initialize detector
        
        Args:
            detector_name: Name of the detector
            config: Configuration dictionary
        """
        self.detector_name = detector_name
        self.config = config
        self.is_enabled = config.get('enabled', True)
        self.processing_times = deque(maxlen=100)  # Keep last 100 processing times
    
    @abstractmethod
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """
        Detect anomalies in frame
        
        Args:
            frame: Current frame as numpy array (H, W, 3)
            frame_idx: Frame index
            timestamp: Frame timestamp
            frame_history: Previous frames for temporal analysis
            
        Returns:
            List of detected anomaly events
        """
        pass
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame before detection
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        # Default: no preprocessing
        return frame
    
    def get_average_processing_time(self) -> float:
        """Get average processing time in milliseconds"""
        if not self.processing_times:
            return 0.0
        return sum(self.processing_times) / len(self.processing_times)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.processing_times:
            return {
                'avg_time_ms': 0.0,
                'min_time_ms': 0.0,
                'max_time_ms': 0.0,
                'sample_count': 0
            }
        
        times = list(self.processing_times)
        return {
            'avg_time_ms': sum(times) / len(times),
            'min_time_ms': min(times),
            'max_time_ms': max(times),
            'sample_count': len(times)
        }


class DetectionPipeline:
    """Main detection pipeline that orchestrates multiple detectors"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize detection pipeline
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.detectors: List[BaseDetector] = []
        self.frame_history: deque = deque(maxlen=config.get('frame_stack', 4))
        self.preprocessing_config = config.get('preprocessing', {})
        self.performance_config = config.get('performance', {})
        
        # Performance monitoring
        self.total_frames_processed = 0
        self.total_processing_time = 0.0
        self.target_latency_ms = self.performance_config.get('target_latency_ms', 8.0)
        
        # Threading for async processing (if needed)
        self.async_processing = config.get('async_processing', False)
        self.processing_queue = deque() if self.async_processing else None
        self.processing_thread = None
        
        logger.info(f"Initialized detection pipeline with frame_stack={self.frame_history.maxlen}")
    
    def add_detector(self, detector: BaseDetector):
        """
        Add a detector to the pipeline
        
        Args:
            detector: Detector instance to add
        """
        self.detectors.append(detector)
        logger.info(f"Added detector: {detector.detector_name}")
    
    def remove_detector(self, detector_name: str) -> bool:
        """
        Remove a detector from the pipeline
        
        Args:
            detector_name: Name of detector to remove
            
        Returns:
            True if detector was found and removed
        """
        for i, detector in enumerate(self.detectors):
            if detector.detector_name == detector_name:
                del self.detectors[i]
                logger.info(f"Removed detector: {detector_name}")
                return True
        return False
    
    def get_detector(self, detector_name: str) -> Optional[BaseDetector]:
        """
        Get detector by name
        
        Args:
            detector_name: Name of detector
            
        Returns:
            Detector instance or None if not found
        """
        for detector in self.detectors:
            if detector.detector_name == detector_name:
                return detector
        return None
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply global preprocessing to frame
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        processed_frame = frame.copy()
        
        # Resize if configured
        resize_target = self.preprocessing_config.get('resize_target')
        if resize_target:
            import cv2
            processed_frame = cv2.resize(processed_frame, tuple(resize_target))
        
        # Normalize if configured
        if self.preprocessing_config.get('normalize', False):
            processed_frame = processed_frame.astype(np.float32) / 255.0
        
        return processed_frame
    
    def update_frame_history(self, frame: np.ndarray, frame_idx: int, 
                           timestamp: float, metadata: Optional[Dict[str, Any]] = None):
        """
        Update frame history buffer
        
        Args:
            frame: Current frame
            frame_idx: Frame index
            timestamp: Frame timestamp
            metadata: Optional frame metadata
        """
        frame_buffer = FrameBuffer(
            frame=frame,
            frame_idx=frame_idx,
            timestamp=timestamp,
            metadata=metadata or {}
        )
        self.frame_history.append(frame_buffer)
    
    def process_frame(self, frame: np.ndarray, frame_idx: int, timestamp: float,
                     metadata: Optional[Dict[str, Any]] = None) -> DetectionResult:
        """
        Process a single frame through all detectors
        
        Args:
            frame: Input frame as numpy array (H, W, 3)
            frame_idx: Frame index
            timestamp: Frame timestamp
            metadata: Optional frame metadata
            
        Returns:
            DetectionResult containing all detected anomalies
        """
        start_time = time.time()
        
        # Preprocess frame
        processed_frame = self.preprocess_frame(frame)
        
        # Update frame history
        self.update_frame_history(processed_frame, frame_idx, timestamp, metadata)
        
        # Run all detectors
        all_anomalies = []
        confidence_scores = {}
        detector_times = {}
        
        for detector in self.detectors:
            if not detector.is_enabled:
                continue
            
            detector_start = time.time()
            
            try:
                # Apply detector-specific preprocessing
                detector_frame = detector.preprocess_frame(processed_frame)
                
                # Run detection
                anomalies = detector.detect(
                    detector_frame, 
                    frame_idx, 
                    timestamp, 
                    list(self.frame_history)
                )
                
                # Record processing time
                detector_time = (time.time() - detector_start) * 1000  # Convert to ms
                detector.processing_times.append(detector_time)
                detector_times[detector.detector_name] = detector_time
                
                # Collect results
                for anomaly in anomalies:
                    anomaly['detector'] = detector.detector_name
                    all_anomalies.append(anomaly)
                    
                    # Extract confidence scores
                    if 'confidence' in anomaly:
                        confidence_scores[f"{detector.detector_name}_{anomaly['type']}"] = anomaly['confidence']
                
            except Exception as e:
                logger.error(f"Error in detector {detector.detector_name}: {e}")
                # Continue with other detectors
        
        # Calculate total processing time
        total_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Update performance statistics
        self.total_frames_processed += 1
        self.total_processing_time += total_time
        
        # Check performance target
        if total_time > self.target_latency_ms:
            logger.warning(f"Frame {frame_idx} processing time {total_time:.2f}ms "
                          f"exceeds target {self.target_latency_ms}ms")
        
        # Create result
        result = DetectionResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            anomalies=all_anomalies,
            processing_time_ms=total_time,
            confidence_scores=confidence_scores,
            metadata={
                'detector_times': detector_times,
                'frame_shape': frame.shape,
                'preprocessing_applied': bool(self.preprocessing_config)
            }
        )
        
        return result
    
    def process_frame_sequence(self, frames: List[np.ndarray], 
                             start_timestamp: float = 0.0,
                             fps: int = 60) -> List[DetectionResult]:
        """
        Process a sequence of frames
        
        Args:
            frames: List of frames to process
            start_timestamp: Starting timestamp
            fps: Frame rate for timestamp calculation
            
        Returns:
            List of DetectionResult objects
        """
        results = []
        
        logger.info(f"Processing sequence of {len(frames)} frames")
        
        for i, frame in enumerate(frames):
            timestamp = start_timestamp + (i / fps)
            result = self.process_frame(frame, i, timestamp)
            results.append(result)
            
            # Progress logging
            if i % 60 == 0:  # Log every second
                logger.debug(f"Processed frame {i}/{len(frames)}")
        
        logger.info(f"Completed processing {len(frames)} frames")
        return results
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get performance summary for the pipeline
        
        Returns:
            Dictionary with performance statistics
        """
        avg_time = (self.total_processing_time / self.total_frames_processed 
                   if self.total_frames_processed > 0 else 0.0)
        
        detector_stats = {}
        for detector in self.detectors:
            detector_stats[detector.detector_name] = detector.get_performance_stats()
        
        return {
            'total_frames_processed': self.total_frames_processed,
            'average_processing_time_ms': avg_time,
            'target_latency_ms': self.target_latency_ms,
            'performance_ratio': avg_time / self.target_latency_ms if self.target_latency_ms > 0 else 0.0,
            'detector_performance': detector_stats
        }
    
    def reset_performance_stats(self):
        """Reset performance statistics"""
        self.total_frames_processed = 0
        self.total_processing_time = 0.0
        
        for detector in self.detectors:
            detector.processing_times.clear()
        
        logger.info("Performance statistics reset")
    
    def enable_detector(self, detector_name: str):
        """Enable a specific detector"""
        detector = self.get_detector(detector_name)
        if detector:
            detector.is_enabled = True
            logger.info(f"Enabled detector: {detector_name}")
    
    def disable_detector(self, detector_name: str):
        """Disable a specific detector"""
        detector = self.get_detector(detector_name)
        if detector:
            detector.is_enabled = False
            logger.info(f"Disabled detector: {detector_name}")
    
    def get_enabled_detectors(self) -> List[str]:
        """Get list of enabled detector names"""
        return [detector.detector_name for detector in self.detectors if detector.is_enabled]
    
    def clear_frame_history(self):
        """Clear frame history buffer"""
        self.frame_history.clear()
        logger.debug("Frame history cleared")


def create_detection_pipeline(config: Dict[str, Any]) -> DetectionPipeline:
    """
    Factory function to create detection pipeline from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        DetectionPipeline instance
    """
    detect_config = config.get('detect', {})
    
    pipeline = DetectionPipeline(detect_config)
    
    logger.info(f"Created detection pipeline with configuration: {detect_config}")
    
    return pipeline