"""
Heuristic-based anomaly detectors for GADS

Fast, explainable detectors for common graphical anomalies using
computer vision techniques and statistical analysis.
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Optional
from skimage.metrics import structural_similarity as ssim
import logging

from gads.detect.pipeline import BaseDetector, FrameBuffer
from gads import AnomalyTypes, Severity

logger = logging.getLogger(__name__)


class BlackWhiteScreenDetector(BaseDetector):
    """Detects black or white screen anomalies using luminance analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('black_white_screen', config)
        
        # Thresholds
        self.black_luminance_max = config.get('black_luminance_max', 10.0)
        self.white_luminance_min = config.get('white_luminance_min', 245.0)
        self.luminance_variance_min = config.get('luminance_variance_min', 2.0)
        self.coverage_threshold = config.get('coverage_threshold', 0.95)  # 95% of pixels
        
        logger.info(f"Initialized BlackWhiteScreenDetector with thresholds: "
                   f"black_max={self.black_luminance_max}, white_min={self.white_luminance_min}")
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Detect black or white screen anomalies"""
        detections = []
        
        # Convert to grayscale for luminance analysis
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        
        # Calculate luminance statistics
        mean_luminance = np.mean(gray)
        luminance_variance = np.var(gray)
        
        # Count pixels in black/white ranges
        total_pixels = gray.size
        black_pixels = np.sum(gray <= self.black_luminance_max)
        white_pixels = np.sum(gray >= self.white_luminance_min)
        
        black_coverage = black_pixels / total_pixels
        white_coverage = white_pixels / total_pixels
        
        # Detect black screen
        if (black_coverage >= self.coverage_threshold and 
            luminance_variance < self.luminance_variance_min):
            
            confidence = min(1.0, black_coverage + (1.0 - luminance_variance / 10.0))
            
            detections.append({
                'type': AnomalyTypes.SYS_BLACK,
                'severity': Severity.HIGH,
                'confidence': confidence,
                'metadata': {
                    'mean_luminance': float(mean_luminance),
                    'luminance_variance': float(luminance_variance),
                    'black_coverage': float(black_coverage)
                }
            })
        
        # Detect white screen
        elif (white_coverage >= self.coverage_threshold and 
              luminance_variance < self.luminance_variance_min):
            
            confidence = min(1.0, white_coverage + (1.0 - luminance_variance / 10.0))
            
            detections.append({
                'type': AnomalyTypes.SYS_WHITE,
                'severity': Severity.HIGH,
                'confidence': confidence,
                'metadata': {
                    'mean_luminance': float(mean_luminance),
                    'luminance_variance': float(luminance_variance),
                    'white_coverage': float(white_coverage)
                }
            })
        
        return detections


class FrameFreezeDetector(BaseDetector):
    """Detects frame freeze anomalies using SSIM comparison"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('frame_freeze', config)
        
        # Thresholds
        self.ssim_threshold = config.get('freeze_ssim_threshold', 0.995)
        self.min_freeze_frames = config.get('freeze_min_frames', 30)  # 0.5s at 60fps
        
        # State tracking
        self.freeze_count = 0
        self.last_frame = None
        self.freeze_start_frame = None
        
        logger.info(f"Initialized FrameFreezeDetector with SSIM threshold: {self.ssim_threshold}")
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Detect frame freeze anomalies"""
        detections = []
        
        # Convert to grayscale for SSIM calculation
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        
        if self.last_frame is not None:
            # Calculate SSIM between current and previous frame
            try:
                similarity = ssim(gray, self.last_frame, data_range=255)
                
                if similarity >= self.ssim_threshold:
                    # Frames are very similar - potential freeze
                    if self.freeze_count == 0:
                        self.freeze_start_frame = frame_idx
                    
                    self.freeze_count += 1
                    
                    # Report freeze if it exceeds minimum duration
                    if self.freeze_count >= self.min_freeze_frames:
                        confidence = min(1.0, similarity + (self.freeze_count / self.min_freeze_frames - 1) * 0.1)
                        
                        detections.append({
                            'type': AnomalyTypes.PERF_FREEZE,
                            'severity': self._get_freeze_severity(self.freeze_count),
                            'confidence': confidence,
                            'metadata': {
                                'ssim_score': float(similarity),
                                'freeze_duration_frames': self.freeze_count,
                                'freeze_start_frame': self.freeze_start_frame
                            }
                        })
                else:
                    # Frames are different - reset freeze counter
                    self.freeze_count = 0
                    self.freeze_start_frame = None
                    
            except Exception as e:
                logger.warning(f"SSIM calculation failed: {e}")
        
        # Update last frame
        self.last_frame = gray.copy()
        
        return detections
    
    def _get_freeze_severity(self, freeze_count: int) -> str:
        """Determine severity based on freeze duration"""
        if freeze_count < 60:  # < 1 second at 60fps
            return Severity.LOW
        elif freeze_count < 180:  # < 3 seconds
            return Severity.MEDIUM
        else:
            return Severity.HIGH


class ScreenTearDetector(BaseDetector):
    """Detects screen tearing using edge discontinuity analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('screen_tear', config)
        
        # Thresholds
        self.edge_threshold = config.get('tear_edge_threshold', 50.0)
        self.discontinuity_threshold = config.get('tear_min_discontinuity', 0.3)
        self.min_tear_width = config.get('min_tear_width', 10)  # pixels
        
        logger.info(f"Initialized ScreenTearDetector with edge threshold: {self.edge_threshold}")
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Detect screen tearing anomalies"""
        detections = []
        
        # Convert to grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        
        height, width = gray.shape
        
        # Calculate horizontal gradients (row-wise differences)
        row_gradients = np.abs(np.diff(gray, axis=1))
        
        # Find rows with significant edge discontinuities
        for row_idx in range(height):
            row_grad = row_gradients[row_idx]
            
            # Find peaks in gradient (potential tear locations)
            peaks = self._find_gradient_peaks(row_grad, self.edge_threshold)
            
            for peak_pos, peak_value in peaks:
                # Check if this could be a tear (significant discontinuity)
                if peak_value > self.edge_threshold:
                    # Calculate confidence based on peak strength and position
                    confidence = min(1.0, peak_value / (self.edge_threshold * 2))
                    
                    # Avoid edges of frame (likely not tears)
                    if self.min_tear_width < peak_pos < width - self.min_tear_width:
                        detections.append({
                            'type': AnomalyTypes.VIS_SCREEN_TEAR,
                            'severity': self._get_tear_severity(peak_value),
                            'confidence': confidence,
                            'metadata': {
                                'tear_position_x': int(peak_pos),
                                'tear_position_y': int(row_idx),
                                'tear_strength': float(peak_value),
                                'tear_position_normalized': float(peak_pos / width)
                            }
                        })
        
        return detections
    
    def _find_gradient_peaks(self, gradient_row: np.ndarray, threshold: float) -> List[tuple]:
        """Find peaks in gradient row that exceed threshold"""
        peaks = []
        
        # Simple peak detection
        for i in range(1, len(gradient_row) - 1):
            if (gradient_row[i] > threshold and 
                gradient_row[i] > gradient_row[i-1] and 
                gradient_row[i] > gradient_row[i+1]):
                peaks.append((i, gradient_row[i]))
        
        return peaks
    
    def _get_tear_severity(self, tear_strength: float) -> str:
        """Determine severity based on tear strength"""
        if tear_strength < self.edge_threshold * 1.5:
            return Severity.LOW
        elif tear_strength < self.edge_threshold * 3:
            return Severity.MEDIUM
        else:
            return Severity.HIGH


class MissingTextureDetector(BaseDetector):
    """Detects missing texture anomalies using color analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('missing_texture', config)
        
        # Common debug colors (RGB)
        self.debug_colors = config.get('debug_colors', [
            [255, 0, 255],  # Magenta
            [255, 0, 0],    # Red
            [0, 255, 0],    # Green
            [0, 0, 255],    # Blue
            [255, 255, 0],  # Yellow
            [0, 255, 255],  # Cyan
        ])
        
        self.color_tolerance = config.get('color_tolerance', 10)
        self.min_patch_size = config.get('min_patch_size', 100)  # pixels
        self.coverage_threshold = config.get('coverage_threshold', 0.01)  # 1% of frame
        
        logger.info(f"Initialized MissingTextureDetector with {len(self.debug_colors)} debug colors")
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Detect missing texture anomalies"""
        detections = []
        
        height, width = frame.shape[:2]
        total_pixels = height * width
        
        for debug_color in self.debug_colors:
            # Create mask for pixels matching debug color (within tolerance)
            color_mask = self._create_color_mask(frame, debug_color, self.color_tolerance)
            
            # Count matching pixels
            matching_pixels = np.sum(color_mask)
            coverage = matching_pixels / total_pixels
            
            if coverage >= self.coverage_threshold:
                # Find connected components to identify patches
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                    color_mask.astype(np.uint8), connectivity=8
                )
                
                # Check for significant patches (ignore background label 0)
                significant_patches = []
                for i in range(1, num_labels):
                    patch_size = stats[i, cv2.CC_STAT_AREA]
                    if patch_size >= self.min_patch_size:
                        significant_patches.append({
                            'size': patch_size,
                            'centroid': centroids[i],
                            'bbox': stats[i]
                        })
                
                if significant_patches:
                    confidence = min(1.0, coverage * 10 + len(significant_patches) * 0.1)
                    
                    detections.append({
                        'type': AnomalyTypes.VIS_MISSING_TEXTURE,
                        'severity': self._get_texture_severity(coverage, len(significant_patches)),
                        'confidence': confidence,
                        'metadata': {
                            'debug_color': debug_color,
                            'coverage': float(coverage),
                            'patch_count': len(significant_patches),
                            'largest_patch_size': max(p['size'] for p in significant_patches),
                            'patches': significant_patches[:5]  # Limit to first 5 patches
                        }
                    })
        
        return detections
    
    def _create_color_mask(self, frame: np.ndarray, target_color: List[int], 
                          tolerance: int) -> np.ndarray:
        """Create binary mask for pixels matching target color within tolerance"""
        target = np.array(target_color)
        
        # Calculate color distance
        color_diff = np.abs(frame.astype(np.int16) - target)
        color_distance = np.sqrt(np.sum(color_diff ** 2, axis=2))
        
        # Create mask
        mask = color_distance <= tolerance
        return mask
    
    def _get_texture_severity(self, coverage: float, patch_count: int) -> str:
        """Determine severity based on coverage and patch count"""
        if coverage < 0.05 and patch_count <= 2:
            return Severity.LOW
        elif coverage < 0.15 and patch_count <= 5:
            return Severity.MEDIUM
        else:
            return Severity.HIGH


class CompressionArtifactDetector(BaseDetector):
    """Detects compression artifacts using texture analysis"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__('compression_artifact', config)
        
        # Thresholds for artifact detection
        self.block_size = config.get('block_size', 8)  # JPEG block size
        self.artifact_threshold = config.get('artifact_threshold', 0.1)
        self.min_artifact_blocks = config.get('min_artifact_blocks', 5)
        
        logger.info(f"Initialized CompressionArtifactDetector with block size: {self.block_size}")
    
    def detect(self, frame: np.ndarray, frame_idx: int, timestamp: float,
               frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """Detect compression artifacts"""
        detections = []
        
        # Convert to grayscale for analysis
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        
        height, width = gray.shape
        
        # Analyze image in blocks
        artifact_blocks = 0
        total_blocks = 0
        artifact_strength = 0.0
        
        for y in range(0, height - self.block_size, self.block_size):
            for x in range(0, width - self.block_size, self.block_size):
                block = gray[y:y+self.block_size, x:x+self.block_size]
                
                # Calculate block variance (low variance indicates compression)
                block_var = np.var(block)
                
                # Calculate edge strength in block
                edges = cv2.Canny(block, 50, 150)
                edge_density = np.sum(edges > 0) / (self.block_size * self.block_size)
                
                # Detect potential compression artifacts
                # (low variance with high edge density suggests blocking artifacts)
                if block_var < 100 and edge_density > self.artifact_threshold:
                    artifact_blocks += 1
                    artifact_strength += edge_density
                
                total_blocks += 1
        
        # Check if enough artifact blocks found
        if artifact_blocks >= self.min_artifact_blocks:
            artifact_ratio = artifact_blocks / total_blocks
            avg_artifact_strength = artifact_strength / artifact_blocks
            
            confidence = min(1.0, artifact_ratio * 5 + avg_artifact_strength)
            
            detections.append({
                'type': AnomalyTypes.VIS_ARTIFACT,
                'severity': self._get_artifact_severity(artifact_ratio, avg_artifact_strength),
                'confidence': confidence,
                'metadata': {
                    'artifact_blocks': artifact_blocks,
                    'total_blocks': total_blocks,
                    'artifact_ratio': float(artifact_ratio),
                    'avg_artifact_strength': float(avg_artifact_strength)
                }
            })
        
        return detections
    
    def _get_artifact_severity(self, artifact_ratio: float, strength: float) -> str:
        """Determine severity based on artifact ratio and strength"""
        if artifact_ratio < 0.1 and strength < 0.2:
            return Severity.LOW
        elif artifact_ratio < 0.3 and strength < 0.5:
            return Severity.MEDIUM
        else:
            return Severity.HIGH


class HeuristicDetector:
    """Main heuristic detector that combines all individual detectors"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize heuristic detector with configuration
        
        Args:
            config: Configuration dictionary with thresholds
        """
        self.config = config
        self.detectors = []
        
        # Initialize individual detectors
        if config.get('enable_black_white_detection', True):
            self.detectors.append(BlackWhiteScreenDetector(config.get('thresholds', {})))
        
        if config.get('enable_freeze_detection', True):
            self.detectors.append(FrameFreezeDetector(config.get('thresholds', {})))
        
        if config.get('enable_tear_detection', True):
            self.detectors.append(ScreenTearDetector(config.get('thresholds', {})))
        
        if config.get('enable_texture_detection', True):
            self.detectors.append(MissingTextureDetector(config.get('thresholds', {})))
        
        if config.get('enable_artifact_detection', True):
            self.detectors.append(CompressionArtifactDetector(config.get('thresholds', {})))
        
        logger.info(f"Initialized HeuristicDetector with {len(self.detectors)} individual detectors")
    
    def get_detectors(self) -> List[BaseDetector]:
        """Get list of individual detectors"""
        return self.detectors
    
    def detect_all(self, frame: np.ndarray, frame_idx: int, timestamp: float,
                   frame_history: List[FrameBuffer]) -> List[Dict[str, Any]]:
        """
        Run all heuristic detectors on frame
        
        Args:
            frame: Input frame
            frame_idx: Frame index
            timestamp: Frame timestamp
            frame_history: Previous frames
            
        Returns:
            List of all detected anomalies
        """
        all_detections = []
        
        for detector in self.detectors:
            if detector.is_enabled:
                try:
                    detections = detector.detect(frame, frame_idx, timestamp, frame_history)
                    all_detections.extend(detections)
                except Exception as e:
                    logger.error(f"Error in {detector.detector_name}: {e}")
        
        return all_detections


def create_heuristic_detectors(config: Dict[str, Any]) -> List[BaseDetector]:
    """
    Factory function to create heuristic detectors from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of BaseDetector instances
    """
    heuristic_detector = HeuristicDetector(config)
    return heuristic_detector.get_detectors()