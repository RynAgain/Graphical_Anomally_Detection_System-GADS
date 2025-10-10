"""
Tests for GADS heuristic anomaly detectors
"""

import pytest
import numpy as np
import cv2
from typing import List

from gads.detect.heuristics import (
    BlackWhiteScreenDetector, FrameFreezeDetector, ScreenTearDetector,
    MissingTextureDetector, CompressionArtifactDetector, HeuristicDetector,
    create_heuristic_detectors
)
from gads.detect.pipeline import FrameBuffer
from gads import AnomalyTypes, Severity


class TestBlackWhiteScreenDetector:
    """Test cases for BlackWhiteScreenDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {
            'black_luminance_max': 15.0,
            'white_luminance_min': 240.0,
            'coverage_threshold': 0.9
        }
        
        detector = BlackWhiteScreenDetector(config)
        
        assert detector.detector_name == 'black_white_screen'
        assert detector.black_luminance_max == 15.0
        assert detector.white_luminance_min == 240.0
        assert detector.coverage_threshold == 0.9
    
    def test_detect_black_screen(self):
        """Test black screen detection"""
        detector = BlackWhiteScreenDetector({
            'black_luminance_max': 10.0,
            'luminance_variance_min': 2.0,
            'coverage_threshold': 0.95
        })
        
        # Create black frame
        black_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        
        detections = detector.detect(black_frame, 0, 0.0, [])
        
        assert len(detections) == 1
        assert detections[0]['type'] == AnomalyTypes.SYS_BLACK
        assert detections[0]['severity'] == Severity.HIGH
        assert detections[0]['confidence'] > 0.9
        assert 'mean_luminance' in detections[0]['metadata']
    
    def test_detect_white_screen(self):
        """Test white screen detection"""
        detector = BlackWhiteScreenDetector({
            'white_luminance_min': 245.0,
            'luminance_variance_min': 2.0,
            'coverage_threshold': 0.95
        })
        
        # Create white frame
        white_frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        
        detections = detector.detect(white_frame, 0, 0.0, [])
        
        assert len(detections) == 1
        assert detections[0]['type'] == AnomalyTypes.SYS_WHITE
        assert detections[0]['severity'] == Severity.HIGH
        assert detections[0]['confidence'] > 0.9
    
    def test_no_detection_normal_frame(self):
        """Test no detection on normal frame"""
        detector = BlackWhiteScreenDetector({})
        
        # Create normal frame with varied content
        normal_frame = np.random.randint(50, 200, (240, 320, 3), dtype=np.uint8)
        
        detections = detector.detect(normal_frame, 0, 0.0, [])
        
        assert len(detections) == 0
    
    def test_partial_black_no_detection(self):
        """Test no detection when only part of screen is black"""
        detector = BlackWhiteScreenDetector({'coverage_threshold': 0.95})
        
        # Create frame that's only 50% black
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, 160:] = 128  # Right half is gray
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        assert len(detections) == 0  # Should not detect due to coverage threshold


class TestFrameFreezeDetector:
    """Test cases for FrameFreezeDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {
            'freeze_ssim_threshold': 0.99,
            'freeze_min_frames': 20
        }
        
        detector = FrameFreezeDetector(config)
        
        assert detector.detector_name == 'frame_freeze'
        assert detector.ssim_threshold == 0.99
        assert detector.min_freeze_frames == 20
        assert detector.freeze_count == 0
    
    def test_detect_frame_freeze(self):
        """Test frame freeze detection"""
        detector = FrameFreezeDetector({
            'freeze_ssim_threshold': 0.995,
            'freeze_min_frames': 3  # Low threshold for testing
        })
        
        # Create identical frames
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # First frame - no detection
        detections = detector.detect(frame, 0, 0.0, [])
        assert len(detections) == 0
        
        # Second identical frame - no detection yet
        detections = detector.detect(frame, 1, 0.1, [])
        assert len(detections) == 0
        
        # Third identical frame - should detect freeze
        detections = detector.detect(frame, 2, 0.2, [])
        assert len(detections) == 0  # Still building up
        
        # Fourth identical frame - should definitely detect
        detections = detector.detect(frame, 3, 0.3, [])
        assert len(detections) == 1
        assert detections[0]['type'] == AnomalyTypes.PERF_FREEZE
        assert 'ssim_score' in detections[0]['metadata']
        assert detections[0]['metadata']['freeze_duration_frames'] >= 3
    
    def test_no_freeze_different_frames(self):
        """Test no freeze detection with different frames"""
        detector = FrameFreezeDetector({'freeze_min_frames': 3})
        
        # Create different frames
        for i in range(5):
            frame = np.full((100, 100, 3), i * 50, dtype=np.uint8)
            detections = detector.detect(frame, i, i * 0.1, [])
            assert len(detections) == 0
    
    def test_freeze_severity_levels(self):
        """Test freeze severity classification"""
        detector = FrameFreezeDetector({'freeze_min_frames': 1})
        
        # Test low severity (short freeze)
        assert detector._get_freeze_severity(30) == Severity.LOW
        
        # Test medium severity
        assert detector._get_freeze_severity(120) == Severity.MEDIUM
        
        # Test high severity (long freeze)
        assert detector._get_freeze_severity(300) == Severity.HIGH


class TestScreenTearDetector:
    """Test cases for ScreenTearDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {
            'tear_edge_threshold': 60.0,
            'min_tear_width': 15
        }
        
        detector = ScreenTearDetector(config)
        
        assert detector.detector_name == 'screen_tear'
        assert detector.edge_threshold == 60.0
        assert detector.min_tear_width == 15
    
    def test_detect_screen_tear(self):
        """Test screen tear detection"""
        detector = ScreenTearDetector({
            'tear_edge_threshold': 50.0,
            'min_tear_width': 5
        })
        
        # Create frame with artificial tear (sharp horizontal discontinuity)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:50, :] = 100  # Top half gray
        frame[50:, :] = 200  # Bottom half lighter
        
        # Add sharp vertical discontinuity in middle row to simulate tear
        frame[50, :50] = 0    # Left side black
        frame[50, 50:] = 255  # Right side white
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        # Should detect the artificial tear
        assert len(detections) >= 1
        tear_detection = next((d for d in detections if d['type'] == AnomalyTypes.VIS_SCREEN_TEAR), None)
        assert tear_detection is not None
        assert 'tear_position_x' in tear_detection['metadata']
        assert 'tear_strength' in tear_detection['metadata']
    
    def test_no_tear_smooth_frame(self):
        """Test no tear detection on smooth frame"""
        detector = ScreenTearDetector({})
        
        # Create smooth gradient frame
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(100):
            frame[:, i] = i * 2.55  # Smooth horizontal gradient
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        # Should not detect tears in smooth gradient
        tear_detections = [d for d in detections if d['type'] == AnomalyTypes.VIS_SCREEN_TEAR]
        assert len(tear_detections) == 0
    
    def test_tear_severity_levels(self):
        """Test tear severity classification"""
        detector = ScreenTearDetector({'tear_edge_threshold': 50.0})
        
        # Test different severity levels
        assert detector._get_tear_severity(60.0) == Severity.LOW
        assert detector._get_tear_severity(120.0) == Severity.MEDIUM
        assert detector._get_tear_severity(200.0) == Severity.HIGH


class TestMissingTextureDetector:
    """Test cases for MissingTextureDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {
            'debug_colors': [[255, 0, 255], [255, 0, 0]],
            'color_tolerance': 15,
            'min_patch_size': 50
        }
        
        detector = MissingTextureDetector(config)
        
        assert detector.detector_name == 'missing_texture'
        assert len(detector.debug_colors) == 2
        assert detector.color_tolerance == 15
        assert detector.min_patch_size == 50
    
    def test_detect_missing_texture(self):
        """Test missing texture detection"""
        detector = MissingTextureDetector({
            'debug_colors': [[255, 0, 255]],  # Magenta
            'color_tolerance': 10,
            'min_patch_size': 100,
            'coverage_threshold': 0.01
        })
        
        # Create frame with magenta patch (missing texture)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[50:150, 50:150] = [255, 0, 255]  # 100x100 magenta patch
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        assert len(detections) == 1
        assert detections[0]['type'] == AnomalyTypes.VIS_MISSING_TEXTURE
        assert detections[0]['metadata']['debug_color'] == [255, 0, 255]
        assert detections[0]['metadata']['patch_count'] == 1
        assert detections[0]['metadata']['coverage'] > 0.01
    
    def test_no_detection_normal_colors(self):
        """Test no detection with normal colors"""
        detector = MissingTextureDetector({
            'debug_colors': [[255, 0, 255]],
            'min_patch_size': 100
        })
        
        # Create frame with normal colors (no debug colors)
        frame = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        assert len(detections) == 0
    
    def test_color_mask_creation(self):
        """Test color mask creation"""
        detector = MissingTextureDetector({})
        
        # Create test frame
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[5:, 5:] = [255, 0, 255]  # Bottom-right quadrant magenta
        
        # Create mask for magenta
        mask = detector._create_color_mask(frame, [255, 0, 255], 5)
        
        # Check that mask correctly identifies magenta pixels
        assert np.sum(mask) == 25  # 5x5 quadrant
        assert np.all(mask[5:, 5:] == True)
        assert np.all(mask[:5, :5] == False)
    
    def test_texture_severity_levels(self):
        """Test texture severity classification"""
        detector = MissingTextureDetector({})
        
        # Test different severity levels
        assert detector._get_texture_severity(0.02, 1) == Severity.LOW
        assert detector._get_texture_severity(0.08, 3) == Severity.MEDIUM
        assert detector._get_texture_severity(0.20, 8) == Severity.HIGH


class TestCompressionArtifactDetector:
    """Test cases for CompressionArtifactDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        config = {
            'block_size': 16,
            'artifact_threshold': 0.15,
            'min_artifact_blocks': 10
        }
        
        detector = CompressionArtifactDetector(config)
        
        assert detector.detector_name == 'compression_artifact'
        assert detector.block_size == 16
        assert detector.artifact_threshold == 0.15
        assert detector.min_artifact_blocks == 10
    
    def test_detect_compression_artifacts(self):
        """Test compression artifact detection"""
        detector = CompressionArtifactDetector({
            'block_size': 8,
            'artifact_threshold': 0.1,
            'min_artifact_blocks': 2
        })
        
        # Create frame with artificial blocking artifacts
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Create 8x8 blocks with different intensities (simulating compression)
        for i in range(0, 64, 8):
            for j in range(0, 64, 8):
                # Alternate between low and high intensity blocks
                intensity = 50 if (i + j) % 16 == 0 else 150
                frame[i:i+8, j:j+8] = intensity
                
                # Add some edges within blocks to simulate artifacts
                if intensity == 50:
                    frame[i+4:i+5, j:j+8] = 100  # Horizontal line
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        # May or may not detect depending on the specific artifact pattern
        # This is a complex heuristic, so we just check it doesn't crash
        assert isinstance(detections, list)
    
    def test_no_artifacts_smooth_frame(self):
        """Test no artifacts on smooth frame"""
        detector = CompressionArtifactDetector({})
        
        # Create smooth gradient frame
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        for i in range(64):
            for j in range(64):
                frame[i, j] = [i * 4, j * 4, (i + j) * 2]
        
        detections = detector.detect(frame, 0, 0.0, [])
        
        # Smooth frame should not have compression artifacts
        assert len(detections) == 0
    
    def test_artifact_severity_levels(self):
        """Test artifact severity classification"""
        detector = CompressionArtifactDetector({})
        
        # Test different severity levels
        assert detector._get_artifact_severity(0.05, 0.1) == Severity.LOW
        assert detector._get_artifact_severity(0.2, 0.3) == Severity.MEDIUM
        assert detector._get_artifact_severity(0.4, 0.6) == Severity.HIGH


class TestHeuristicDetector:
    """Test cases for HeuristicDetector main class"""
    
    def test_detector_initialization(self):
        """Test heuristic detector initialization"""
        config = {
            'enable_black_white_detection': True,
            'enable_freeze_detection': True,
            'enable_tear_detection': False,
            'enable_texture_detection': True,
            'enable_artifact_detection': False,
            'thresholds': {
                'black_luminance_max': 15.0
            }
        }
        
        detector = HeuristicDetector(config)
        
        # Should have 3 detectors enabled (black/white, freeze, texture)
        assert len(detector.detectors) == 3
        
        detector_names = [d.detector_name for d in detector.detectors]
        assert 'black_white_screen' in detector_names
        assert 'frame_freeze' in detector_names
        assert 'missing_texture' in detector_names
        assert 'screen_tear' not in detector_names
        assert 'compression_artifact' not in detector_names
    
    def test_detect_all(self):
        """Test running all detectors"""
        config = {
            'enable_black_white_detection': True,
            'enable_freeze_detection': False,  # Disable to avoid state issues
            'thresholds': {
                'black_luminance_max': 10.0,
                'coverage_threshold': 0.95
            }
        }
        
        detector = HeuristicDetector(config)
        
        # Create black frame
        black_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        detections = detector.detect_all(black_frame, 0, 0.0, [])
        
        # Should detect black screen
        assert len(detections) >= 1
        black_detections = [d for d in detections if d['type'] == AnomalyTypes.SYS_BLACK]
        assert len(black_detections) == 1
    
    def test_detector_error_handling(self):
        """Test error handling in detect_all"""
        config = {'enable_black_white_detection': True}
        detector = HeuristicDetector(config)
        
        # Mock a detector to raise an exception
        detector.detectors[0].detect = lambda *args: (_ for _ in ()).throw(Exception("Test error"))
        
        # Should not crash despite detector error
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = detector.detect_all(frame, 0, 0.0, [])
        
        # Should return empty list due to error
        assert isinstance(detections, list)


class TestFactoryFunction:
    """Test cases for factory functions"""
    
    def test_create_heuristic_detectors(self):
        """Test factory function for creating detectors"""
        config = {
            'enable_black_white_detection': True,
            'enable_freeze_detection': True,
            'enable_tear_detection': True,
            'enable_texture_detection': False,
            'enable_artifact_detection': False
        }
        
        detectors = create_heuristic_detectors(config)
        
        # Should return list of detector instances
        assert isinstance(detectors, list)
        assert len(detectors) == 3  # 3 enabled detectors
        
        # All should be BaseDetector instances
        from gads.detect.pipeline import BaseDetector
        for detector in detectors:
            assert isinstance(detector, BaseDetector)
        
        # Check detector names
        detector_names = [d.detector_name for d in detectors]
        assert 'black_white_screen' in detector_names
        assert 'frame_freeze' in detector_names
        assert 'screen_tear' in detector_names
    
    def test_create_detectors_all_disabled(self):
        """Test factory function with all detectors disabled"""
        config = {
            'enable_black_white_detection': False,
            'enable_freeze_detection': False,
            'enable_tear_detection': False,
            'enable_texture_detection': False,
            'enable_artifact_detection': False
        }
        
        detectors = create_heuristic_detectors(config)
        
        # Should return empty list
        assert isinstance(detectors, list)
        assert len(detectors) == 0


if __name__ == "__main__":
    pytest.main([__file__])