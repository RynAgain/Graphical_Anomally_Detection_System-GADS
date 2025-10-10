"""
Tests for GADS anomaly injection framework
"""

import pytest
import numpy as np
import cv2

from gads.gen.injectors import (
    BlackScreenInjector, WhiteScreenInjector, FrameFreezeInjector,
    ScreenTearInjector, UIScaleInjector, MissingTextureInjector,
    CompressionArtifactInjector, PerformanceJankInjector,
    AnomalyInjectionPipeline, create_injector, create_pipeline_from_config
)
from gads import AnomalyTypes, Severity


class TestAnomalyInjectors:
    """Test cases for individual anomaly injectors"""
    
    def create_test_frame(self, width=320, height=240):
        """Create a test frame with some content"""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Add some content - gradient background
        for y in range(height):
            for x in range(width):
                frame[y, x] = [x % 256, y % 256, (x + y) % 256]
        return frame
    
    def test_black_screen_injector(self):
        """Test black screen anomaly injection"""
        injector = BlackScreenInjector()
        injector.set_timing(10, 20)
        
        frame = self.create_test_frame()
        
        # Frame outside range should be unchanged
        result = injector.inject(frame, 5)
        assert np.array_equal(result, frame)
        
        # Frame inside range should be black
        result = injector.inject(frame, 15)
        expected_black = np.zeros_like(frame)
        assert np.array_equal(result, expected_black)
    
    def test_white_screen_injector(self):
        """Test white screen anomaly injection"""
        injector = WhiteScreenInjector()
        injector.set_timing(5, 10)
        
        frame = self.create_test_frame()
        
        # Frame outside range should be unchanged
        result = injector.inject(frame, 15)
        assert np.array_equal(result, frame)
        
        # Frame inside range should be white
        result = injector.inject(frame, 7)
        expected_white = np.full_like(frame, 255)
        assert np.array_equal(result, expected_white)
    
    def test_frame_freeze_injector(self):
        """Test frame freeze anomaly injection"""
        injector = FrameFreezeInjector()
        injector.set_timing(10, 15)
        
        frame1 = self.create_test_frame()
        frame2 = self.create_test_frame(width=320, height=240)
        frame2.fill(128)  # Different content
        
        # First frame in range should pass through
        result1 = injector.inject(frame1, 10)
        assert np.array_equal(result1, frame1)
        
        # Subsequent frames should return the frozen frame
        result2 = injector.inject(frame2, 11)
        assert np.array_equal(result2, frame1)  # Should be frozen to frame1
        
        # Frame outside range should reset
        result3 = injector.inject(frame2, 20)
        assert np.array_equal(result3, frame2)
    
    def test_screen_tear_injector(self):
        """Test screen tearing anomaly injection"""
        injector = ScreenTearInjector()
        injector.set_timing(5, 10)
        injector.set_params({'tear_position': 0.5})
        
        frame1 = self.create_test_frame()
        frame1.fill(100)  # Solid gray
        
        frame2 = self.create_test_frame()
        frame2.fill(200)  # Solid light gray
        
        # First frame should pass through and be stored
        result1 = injector.inject(frame1, 5)
        assert np.array_equal(result1, frame1)
        
        # Second frame should have tearing (top half from frame1, bottom from frame2)
        result2 = injector.inject(frame2, 6)
        height = frame2.shape[0]
        tear_line = height // 2
        
        # Top half should be from previous frame (frame1)
        assert np.all(result2[:tear_line] == 100)
        # Bottom half should be from current frame (frame2)
        assert np.all(result2[tear_line:] == 200)
    
    def test_ui_scale_injector(self):
        """Test UI scaling anomaly injection"""
        injector = UIScaleInjector()
        injector.set_timing(5, 10)
        injector.set_params({'scale_factor': 1.5})
        
        frame = self.create_test_frame()
        
        # Frame outside range should be unchanged
        result = injector.inject(frame, 15)
        assert np.array_equal(result, frame)
        
        # Frame inside range should have UI region modified
        result = injector.inject(frame, 7)
        # The UI region should be different from original
        assert not np.array_equal(result[:100, :250], frame[:100, :250])
    
    def test_missing_texture_injector(self):
        """Test missing texture anomaly injection"""
        injector = MissingTextureInjector()
        injector.set_timing(5, 10)
        injector.set_params({'debug_color': [255, 0, 255], 'patch_count': 2})
        
        frame = self.create_test_frame()
        
        # Frame outside range should be unchanged
        result = injector.inject(frame, 15)
        assert np.array_equal(result, frame)
        
        # Frame inside range should have magenta patches
        result = injector.inject(frame, 7)
        # Should contain some magenta pixels
        magenta_pixels = np.sum(np.all(result == [255, 0, 255], axis=2))
        assert magenta_pixels > 0
    
    def test_compression_artifact_injector(self):
        """Test compression artifact anomaly injection"""
        injector = CompressionArtifactInjector()
        injector.set_timing(5, 10)
        injector.set_params({'quality': 5})  # Very low quality
        
        frame = self.create_test_frame()
        
        # Frame outside range should be unchanged
        result = injector.inject(frame, 15)
        assert np.array_equal(result, frame)
        
        # Frame inside range should have compression artifacts
        result = injector.inject(frame, 7)
        # Compressed frame should be different but similar
        assert not np.array_equal(result, frame)
        # Should still have same shape
        assert result.shape == frame.shape
    
    def test_performance_jank_injector(self):
        """Test performance jank anomaly injection"""
        injector = PerformanceJankInjector()
        injector.set_timing(5, 10)
        injector.set_params({'drop_ratio': 1.0})  # Always drop frames
        
        frame1 = self.create_test_frame()
        frame1.fill(100)
        
        frame2 = self.create_test_frame()
        frame2.fill(200)
        
        # First frame should pass through
        result1 = injector.inject(frame1, 5)
        assert np.array_equal(result1, frame1)
        
        # Second frame should be "dropped" (return previous frame)
        result2 = injector.inject(frame2, 6)
        assert np.array_equal(result2, frame1)  # Should return previous frame
    
    def test_ground_truth_event_generation(self):
        """Test ground truth event generation"""
        injector = BlackScreenInjector(Severity.HIGH)
        injector.set_timing(10, 20)
        injector.set_params({'test_param': 'test_value'})
        
        event = injector.get_ground_truth_event(15, 2.5)
        
        assert event['t'] == 2.5
        assert event['type'] == AnomalyTypes.SYS_BLACK
        assert event['severity'] == Severity.HIGH
        assert event['frame_idx'] == 15
        assert event['params']['test_param'] == 'test_value'


class TestAnomalyInjectionPipeline:
    """Test cases for anomaly injection pipeline"""
    
    def create_test_frame(self, width=320, height=240):
        """Create a test frame with some content"""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame.fill(128)  # Gray background
        return frame
    
    def test_pipeline_creation(self):
        """Test pipeline creation and injector management"""
        pipeline = AnomalyInjectionPipeline()
        pipeline.set_frame_rate(60)
        
        # Add injectors
        black_injector = BlackScreenInjector()
        pipeline.add_injector(black_injector, start_time=1.0, duration=2.0)
        
        white_injector = WhiteScreenInjector()
        pipeline.add_injector(white_injector, start_time=5.0, duration=1.0)
        
        assert len(pipeline.injectors) == 2
        
        # Check timing was set correctly
        assert black_injector.start_frame == 60  # 1.0s * 60fps
        assert black_injector.end_frame == 180   # (1.0 + 2.0)s * 60fps
        assert white_injector.start_frame == 300 # 5.0s * 60fps
        assert white_injector.end_frame == 360   # (5.0 + 1.0)s * 60fps
    
    def test_pipeline_frame_injection(self):
        """Test frame injection through pipeline"""
        pipeline = AnomalyInjectionPipeline()
        pipeline.set_frame_rate(10)  # 10 FPS for easier testing
        
        # Add black screen injector at 1-2 seconds (frames 10-20)
        black_injector = BlackScreenInjector()
        pipeline.add_injector(black_injector, start_time=1.0, duration=1.0)
        
        frame = self.create_test_frame()
        
        # Frame before anomaly
        result, events = pipeline.inject_frame(frame, 5, 0.5)
        assert np.array_equal(result, frame)
        assert len(events) == 0
        
        # Frame during anomaly
        result, events = pipeline.inject_frame(frame, 15, 1.5)
        expected_black = np.zeros_like(frame)
        assert np.array_equal(result, expected_black)
        assert len(events) == 1
        assert events[0]['type'] == AnomalyTypes.SYS_BLACK
        
        # Frame after anomaly
        result, events = pipeline.inject_frame(frame, 25, 2.5)
        assert np.array_equal(result, frame)
        assert len(events) == 0
    
    def test_multiple_simultaneous_injectors(self):
        """Test multiple injectors active at the same time"""
        pipeline = AnomalyInjectionPipeline()
        pipeline.set_frame_rate(10)
        
        # Add overlapping injectors
        black_injector = BlackScreenInjector()
        pipeline.add_injector(black_injector, start_time=1.0, duration=2.0)
        
        # This won't be visible due to black screen, but should generate events
        texture_injector = MissingTextureInjector()
        pipeline.add_injector(texture_injector, start_time=1.5, duration=1.0)
        
        frame = self.create_test_frame()
        
        # Frame with both injectors active
        result, events = pipeline.inject_frame(frame, 18, 1.8)
        
        # Should have events from both injectors
        assert len(events) == 2
        event_types = [event['type'] for event in events]
        assert AnomalyTypes.SYS_BLACK in event_types
        assert AnomalyTypes.VIS_MISSING_TEXTURE in event_types
    
    def test_clear_injectors(self):
        """Test clearing all injectors"""
        pipeline = AnomalyInjectionPipeline()
        
        black_injector = BlackScreenInjector()
        pipeline.add_injector(black_injector, start_time=1.0, duration=1.0)
        
        assert len(pipeline.injectors) == 1
        
        pipeline.clear_injectors()
        assert len(pipeline.injectors) == 0


class TestFactoryFunctions:
    """Test cases for factory functions"""
    
    def test_create_injector(self):
        """Test injector factory function"""
        injector = create_injector(AnomalyTypes.SYS_BLACK, Severity.HIGH)
        assert isinstance(injector, BlackScreenInjector)
        assert injector.anomaly_type == AnomalyTypes.SYS_BLACK
        assert injector.severity == Severity.HIGH
        
        injector = create_injector(AnomalyTypes.PERF_FREEZE, Severity.LOW)
        assert isinstance(injector, FrameFreezeInjector)
        assert injector.severity == Severity.LOW
        
        # Test unknown anomaly type
        with pytest.raises(ValueError, match="Unknown anomaly type"):
            create_injector("UNKNOWN_TYPE")
    
    def test_create_pipeline_from_config(self):
        """Test pipeline creation from configuration"""
        config = [
            {
                'type': AnomalyTypes.SYS_BLACK,
                'start_s': 1.0,
                'duration_s': 2.0,
                'severity': Severity.HIGH,
                'params': {}
            },
            {
                'type': AnomalyTypes.VIS_SCREEN_TEAR,
                'start_s': 5.0,
                'duration_s': 1.0,
                'severity': Severity.MEDIUM,
                'params': {'tear_position': 0.3}
            }
        ]
        
        pipeline = create_pipeline_from_config(config, fps=30)
        
        assert len(pipeline.injectors) == 2
        assert pipeline.frame_rate == 30
        
        # Check first injector
        injector1 = pipeline.injectors[0]
        assert isinstance(injector1, BlackScreenInjector)
        assert injector1.start_frame == 30  # 1.0s * 30fps
        assert injector1.end_frame == 90   # (1.0 + 2.0)s * 30fps
        
        # Check second injector
        injector2 = pipeline.injectors[1]
        assert isinstance(injector2, ScreenTearInjector)
        assert injector2.start_frame == 150  # 5.0s * 30fps
        assert injector2.end_frame == 180    # (5.0 + 1.0)s * 30fps
        assert injector2.params['tear_position'] == 0.3


if __name__ == "__main__":
    pytest.main([__file__])