"""
Anomaly injection framework for synthetic graphics generation

Provides various anomaly injectors that can modify frames to simulate
different types of graphical issues for detection training and testing.
"""

import numpy as np
import cv2
from typing import Dict, Any, Optional, Tuple, List
from abc import ABC, abstractmethod
import random
import logging

from gads import AnomalyTypes, Severity

logger = logging.getLogger(__name__)


class AnomalyInjector(ABC):
    """Base class for anomaly injectors"""
    
    def __init__(self, anomaly_type: str, severity: str = Severity.MEDIUM):
        """
        Initialize anomaly injector
        
        Args:
            anomaly_type: Type of anomaly (from AnomalyTypes)
            severity: Severity level (low, med, high)
        """
        self.anomaly_type = anomaly_type
        self.severity = severity
        self.is_active = False
        self.start_frame = 0
        self.end_frame = 0
        self.params = {}
    
    def set_timing(self, start_frame: int, end_frame: int):
        """Set the frame range for anomaly injection"""
        self.start_frame = start_frame
        self.end_frame = end_frame
    
    def set_params(self, params: Dict[str, Any]):
        """Set anomaly-specific parameters"""
        self.params = params
    
    def should_inject(self, frame_idx: int) -> bool:
        """Check if anomaly should be injected for this frame"""
        return self.start_frame <= frame_idx <= self.end_frame
    
    @abstractmethod
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """
        Inject anomaly into frame
        
        Args:
            frame: Input frame as numpy array (H, W, 3)
            frame_idx: Current frame index
            
        Returns:
            Modified frame with anomaly injected
        """
        pass
    
    def get_ground_truth_event(self, frame_idx: int, timestamp: float) -> Dict[str, Any]:
        """
        Generate ground truth event for this frame
        
        Args:
            frame_idx: Current frame index
            timestamp: Current timestamp
            
        Returns:
            Ground truth event dictionary
        """
        return {
            "t": timestamp,
            "type": self.anomaly_type,
            "severity": self.severity,
            "frame_idx": frame_idx,
            "params": self.params.copy()
        }


class BlackScreenInjector(AnomalyInjector):
    """Injects black screen anomaly"""
    
    def __init__(self, severity: str = Severity.HIGH):
        super().__init__(AnomalyTypes.SYS_BLACK, severity)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject black screen"""
        if not self.should_inject(frame_idx):
            return frame
        
        # Create completely black frame
        black_frame = np.zeros_like(frame)
        return black_frame


class WhiteScreenInjector(AnomalyInjector):
    """Injects white screen anomaly"""
    
    def __init__(self, severity: str = Severity.HIGH):
        super().__init__(AnomalyTypes.SYS_WHITE, severity)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject white screen"""
        if not self.should_inject(frame_idx):
            return frame
        
        # Create completely white frame
        white_frame = np.full_like(frame, 255)
        return white_frame


class FrameFreezeInjector(AnomalyInjector):
    """Injects frame freeze anomaly by repeating the same frame"""
    
    def __init__(self, severity: str = Severity.MEDIUM):
        super().__init__(AnomalyTypes.PERF_FREEZE, severity)
        self.frozen_frame = None
        self.freeze_start_frame = None
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject frame freeze"""
        if not self.should_inject(frame_idx):
            self.frozen_frame = None
            self.freeze_start_frame = None
            return frame
        
        # Capture the first frame to freeze
        if self.frozen_frame is None:
            self.frozen_frame = frame.copy()
            self.freeze_start_frame = frame_idx
            return frame
        
        # Return the frozen frame
        return self.frozen_frame


class ScreenTearInjector(AnomalyInjector):
    """Injects screen tearing by splicing parts of consecutive frames"""
    
    def __init__(self, severity: str = Severity.MEDIUM):
        super().__init__(AnomalyTypes.VIS_SCREEN_TEAR, severity)
        self.previous_frame = None
        self.tear_position = 0.5  # Default to middle of screen
    
    def set_params(self, params: Dict[str, Any]):
        """Set tearing parameters"""
        super().set_params(params)
        self.tear_position = params.get('tear_position', 0.5)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject screen tearing"""
        if not self.should_inject(frame_idx):
            self.previous_frame = frame.copy()
            return frame
        
        if self.previous_frame is None:
            self.previous_frame = frame.copy()
            return frame
        
        # Create torn frame by combining parts of current and previous frames
        height = frame.shape[0]
        tear_line = int(height * self.tear_position)
        
        torn_frame = frame.copy()
        torn_frame[:tear_line] = self.previous_frame[:tear_line]
        
        self.previous_frame = frame.copy()
        return torn_frame


class UIScaleInjector(AnomalyInjector):
    """Injects UI scaling artifacts by warping UI regions"""
    
    def __init__(self, severity: str = Severity.MEDIUM):
        super().__init__(AnomalyTypes.VIS_UI_SCALE, severity)
        self.scale_factor = 1.125  # Default non-integer scaling
    
    def set_params(self, params: Dict[str, Any]):
        """Set scaling parameters"""
        super().set_params(params)
        self.scale_factor = params.get('scale_factor', 1.125)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject UI scaling artifacts"""
        if not self.should_inject(frame_idx):
            return frame
        
        # Define UI region (top-left corner where HUD typically is)
        height, width = frame.shape[:2]
        ui_region = (0, 0, min(250, width//3), min(100, height//4))
        x1, y1, x2, y2 = ui_region
        
        # Extract UI region
        ui_patch = frame[y1:y2, x1:x2].copy()
        
        # Scale the UI patch
        scaled_height = int((y2 - y1) * self.scale_factor)
        scaled_width = int((x2 - x1) * self.scale_factor)
        
        if scaled_height > 0 and scaled_width > 0:
            scaled_ui = cv2.resize(ui_patch, (scaled_width, scaled_height))
            
            # Place scaled UI back (may cause clipping/artifacts)
            end_y = min(y1 + scaled_height, height)
            end_x = min(x1 + scaled_width, width)
            
            frame[y1:end_y, x1:end_x] = scaled_ui[:end_y-y1, :end_x-x1]
        
        return frame


class MissingTextureInjector(AnomalyInjector):
    """Injects missing texture anomaly by replacing regions with debug colors"""
    
    def __init__(self, severity: str = Severity.MEDIUM):
        super().__init__(AnomalyTypes.VIS_MISSING_TEXTURE, severity)
        self.debug_color = (255, 0, 255)  # Magenta debug color
        self.patch_count = 3
    
    def set_params(self, params: Dict[str, Any]):
        """Set missing texture parameters"""
        super().set_params(params)
        self.debug_color = tuple(params.get('debug_color', [255, 0, 255]))
        self.patch_count = params.get('patch_count', 3)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject missing texture patches"""
        if not self.should_inject(frame_idx):
            return frame
        
        height, width = frame.shape[:2]
        modified_frame = frame.copy()
        
        # Create random patches with debug color
        random.seed(frame_idx)  # Deterministic placement
        
        for _ in range(self.patch_count):
            # Random patch size and position
            patch_w = random.randint(20, width//8)
            patch_h = random.randint(20, height//8)
            x = random.randint(0, width - patch_w)
            y = random.randint(0, height - patch_h)
            
            # Fill patch with debug color
            modified_frame[y:y+patch_h, x:x+patch_w] = self.debug_color
        
        return modified_frame


class CompressionArtifactInjector(AnomalyInjector):
    """Injects compression artifacts by applying heavy JPEG compression"""
    
    def __init__(self, severity: str = Severity.LOW):
        super().__init__(AnomalyTypes.VIS_ARTIFACT, severity)
        self.quality = 10  # Low JPEG quality
    
    def set_params(self, params: Dict[str, Any]):
        """Set compression parameters"""
        super().set_params(params)
        self.quality = params.get('quality', 10)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject compression artifacts"""
        if not self.should_inject(frame_idx):
            return frame
        
        # Apply JPEG compression and decompression
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        _, encoded_img = cv2.imencode('.jpg', frame, encode_param)
        compressed_frame = cv2.imdecode(encoded_img, cv2.IMREAD_COLOR)
        
        return compressed_frame if compressed_frame is not None else frame


class PerformanceJankInjector(AnomalyInjector):
    """Simulates performance jank by duplicating or dropping frames"""
    
    def __init__(self, severity: str = Severity.MEDIUM):
        super().__init__(AnomalyTypes.PERF_JANK, severity)
        self.drop_ratio = 0.3  # 30% frame drops
        self.previous_frame = None
        self.frame_counter = 0
    
    def set_params(self, params: Dict[str, Any]):
        """Set jank parameters"""
        super().set_params(params)
        self.drop_ratio = params.get('drop_ratio', 0.3)
    
    def inject(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Inject performance jank"""
        if not self.should_inject(frame_idx):
            self.previous_frame = frame.copy()
            return frame
        
        # Simulate frame drops by returning previous frame
        random.seed(frame_idx)
        if random.random() < self.drop_ratio and self.previous_frame is not None:
            return self.previous_frame  # "Drop" current frame
        
        self.previous_frame = frame.copy()
        return frame


class AnomalyInjectionPipeline:
    """Pipeline for managing multiple anomaly injectors"""
    
    def __init__(self):
        self.injectors: List[AnomalyInjector] = []
        self.frame_rate = 60
    
    def add_injector(self, injector: AnomalyInjector, start_time: float, 
                    duration: float, params: Optional[Dict[str, Any]] = None):
        """
        Add an anomaly injector to the pipeline
        
        Args:
            injector: Anomaly injector instance
            start_time: Start time in seconds
            duration: Duration in seconds
            params: Optional parameters for the injector
        """
        start_frame = int(start_time * self.frame_rate)
        end_frame = int((start_time + duration) * self.frame_rate)
        
        injector.set_timing(start_frame, end_frame)
        if params:
            injector.set_params(params)
        
        self.injectors.append(injector)
        logger.info(f"Added {injector.anomaly_type} injector: frames {start_frame}-{end_frame}")
    
    def set_frame_rate(self, fps: int):
        """Set the frame rate for timing calculations"""
        self.frame_rate = fps
    
    def inject_frame(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Apply all active injectors to a frame
        
        Args:
            frame: Input frame
            frame_idx: Current frame index
            timestamp: Current timestamp
            
        Returns:
            Tuple of (modified_frame, ground_truth_events)
        """
        modified_frame = frame.copy()
        ground_truth_events = []
        
        for injector in self.injectors:
            if injector.should_inject(frame_idx):
                modified_frame = injector.inject(modified_frame, frame_idx)
                event = injector.get_ground_truth_event(frame_idx, timestamp)
                ground_truth_events.append(event)
        
        return modified_frame, ground_truth_events
    
    def clear_injectors(self):
        """Clear all injectors from pipeline"""
        self.injectors.clear()


def create_injector(anomaly_type: str, severity: str = Severity.MEDIUM) -> AnomalyInjector:
    """
    Factory function to create anomaly injectors
    
    Args:
        anomaly_type: Type of anomaly to create
        severity: Severity level
        
    Returns:
        AnomalyInjector instance
    """
    injector_map = {
        AnomalyTypes.SYS_BLACK: BlackScreenInjector,
        AnomalyTypes.SYS_WHITE: WhiteScreenInjector,
        AnomalyTypes.PERF_FREEZE: FrameFreezeInjector,
        AnomalyTypes.VIS_SCREEN_TEAR: ScreenTearInjector,
        AnomalyTypes.VIS_UI_SCALE: UIScaleInjector,
        AnomalyTypes.VIS_MISSING_TEXTURE: MissingTextureInjector,
        AnomalyTypes.VIS_ARTIFACT: CompressionArtifactInjector,
        AnomalyTypes.PERF_JANK: PerformanceJankInjector,
    }
    
    if anomaly_type not in injector_map:
        raise ValueError(f"Unknown anomaly type: {anomaly_type}")
    
    return injector_map[anomaly_type](severity)


def create_pipeline_from_config(inject_config: List[Dict[str, Any]], fps: int = 60) -> AnomalyInjectionPipeline:
    """
    Create injection pipeline from configuration
    
    Args:
        inject_config: List of injection configurations
        fps: Frame rate for timing calculations
        
    Returns:
        AnomalyInjectionPipeline instance
    """
    pipeline = AnomalyInjectionPipeline()
    pipeline.set_frame_rate(fps)
    
    for config in inject_config:
        anomaly_type = config['type']
        start_time = config['start_s']
        duration = config['duration_s']
        severity = config.get('severity', Severity.MEDIUM)
        params = config.get('params', {})
        
        injector = create_injector(anomaly_type, severity)
        pipeline.add_injector(injector, start_time, duration, params)
    
    return pipeline