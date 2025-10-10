"""
Tests for GADS synthetic renderer
"""

import pytest
import numpy as np
import tempfile
import os

from gads.gen.renderer import SyntheticRenderer, MovingCircle, MovingRectangle, create_renderer


class TestSyntheticRenderer:
    """Test cases for SyntheticRenderer class"""
    
    def test_renderer_initialization(self):
        """Test renderer initialization"""
        renderer = SyntheticRenderer(640, 480, seed=42, headless=True)
        
        assert renderer.width == 640
        assert renderer.height == 480
        assert renderer.seed == 42
        assert renderer.headless == True
        assert renderer.frame_count == 0
        assert len(renderer.objects) == 0
        
        renderer.cleanup()
    
    def test_render_single_frame(self):
        """Test rendering a single frame"""
        renderer = SyntheticRenderer(320, 240, seed=42, headless=True)
        
        frame = renderer.render_frame(enable_ui=False)
        
        # Check frame properties
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (240, 320, 3)  # (height, width, channels)
        assert frame.dtype == np.uint8
        
        # Check that frame is not all zeros (should have background color)
        assert not np.all(frame == 0)
        
        renderer.cleanup()
    
    def test_render_with_ui(self):
        """Test rendering with UI overlay"""
        renderer = SyntheticRenderer(320, 240, seed=42, headless=True)
        
        frame_no_ui = renderer.render_frame(enable_ui=False)
        renderer.frame_count = 0  # Reset for fair comparison
        frame_with_ui = renderer.render_frame(enable_ui=True)
        
        # Frames should be different when UI is enabled
        assert not np.array_equal(frame_no_ui, frame_with_ui)
        
        renderer.cleanup()
    
    def test_add_moving_objects(self):
        """Test adding moving objects to scene"""
        renderer = SyntheticRenderer(640, 480, seed=42, headless=True)
        
        # Initially no objects
        assert len(renderer.objects) == 0
        
        # Add objects
        renderer.add_moving_objects(5)
        assert len(renderer.objects) == 5
        
        # Clear objects
        renderer.clear_objects()
        assert len(renderer.objects) == 0
        
        renderer.cleanup()
    
    def test_render_with_objects(self):
        """Test rendering with moving objects"""
        renderer = SyntheticRenderer(320, 240, seed=42, headless=True)
        
        # Render without objects
        frame_empty = renderer.render_frame(enable_ui=False)
        
        # Add objects and render
        renderer.add_moving_objects(3)
        renderer.frame_count = 0  # Reset for fair comparison
        frame_with_objects = renderer.render_frame(enable_ui=False)
        
        # Frames should be different
        assert not np.array_equal(frame_empty, frame_with_objects)
        
        renderer.cleanup()
    
    def test_render_sequence(self):
        """Test rendering a sequence of frames"""
        renderer = SyntheticRenderer(160, 120, seed=42, headless=True)
        renderer.add_moving_objects(2)
        
        # Render short sequence
        frames = renderer.render_sequence(duration_s=0.5, fps=10, enable_ui=False)
        
        # Should have 5 frames (0.5s * 10fps)
        assert len(frames) == 5
        
        # All frames should have correct shape
        for frame in frames:
            assert frame.shape == (120, 160, 3)
            assert frame.dtype == np.uint8
        
        # Frames should be different (objects are moving)
        assert not np.array_equal(frames[0], frames[-1])
        
        renderer.cleanup()
    
    def test_deterministic_rendering(self):
        """Test that rendering is deterministic with same seed"""
        # Create two renderers with same seed
        renderer1 = SyntheticRenderer(320, 240, seed=123, headless=True)
        renderer2 = SyntheticRenderer(320, 240, seed=123, headless=True)
        
        # Add same number of objects
        renderer1.add_moving_objects(3)
        renderer2.add_moving_objects(3)
        
        # Render frames
        frame1 = renderer1.render_frame(enable_ui=False)
        frame2 = renderer2.render_frame(enable_ui=False)
        
        # Frames should be identical
        assert np.array_equal(frame1, frame2)
        
        renderer1.cleanup()
        renderer2.cleanup()
    
    def test_background_color(self):
        """Test setting background color"""
        renderer = SyntheticRenderer(100, 100, seed=42, headless=True)
        
        # Set red background
        renderer.set_background_color((255, 0, 0))
        frame = renderer.render_frame(enable_ui=False)
        
        # Check that background is red (most pixels should be red)
        red_pixels = np.sum(frame[:, :, 0] == 255)
        total_pixels = frame.shape[0] * frame.shape[1]
        
        # At least 80% of pixels should be red (allowing for some UI elements)
        assert red_pixels / total_pixels > 0.8
        
        renderer.cleanup()
    
    def test_create_renderer_from_config(self):
        """Test creating renderer from configuration"""
        config = {
            'run': {
                'resolution': [640, 480],
                'seed': 42
            },
            'scene': {
                'background_color': [255, 255, 0],  # Yellow
                'enable_moving_objects': True,
                'object_count': 3
            }
        }
        
        renderer = create_renderer(config)
        
        assert renderer.width == 640
        assert renderer.height == 480
        assert renderer.seed == 42
        assert len(renderer.objects) == 3
        assert renderer.background_color == (255, 255, 0)
        
        renderer.cleanup()


class TestRenderObjects:
    """Test cases for render objects"""
    
    def test_moving_circle(self):
        """Test MovingCircle object"""
        circle = MovingCircle(100, 100, 20, (255, 0, 0), 50, -30)
        
        assert circle.x == 100
        assert circle.y == 100
        assert circle.radius == 20
        assert circle.color == (255, 0, 0)
        assert circle.velocity_x == 50
        assert circle.velocity_y == -30
        
        # Test update
        circle.update(1.0, 800, 600)  # 1 second
        assert circle.x == 150  # 100 + 50*1
        assert circle.y == 70   # 100 + (-30)*1
    
    def test_moving_rectangle(self):
        """Test MovingRectangle object"""
        rect = MovingRectangle(50, 50, 40, 30, (0, 255, 0), 25, 15)
        
        assert rect.x == 50
        assert rect.y == 50
        assert rect.width == 40
        assert rect.height == 30
        assert rect.color == (0, 255, 0)
        assert rect.velocity_x == 25
        assert rect.velocity_y == 15
        
        # Test update
        rect.update(2.0, 800, 600)  # 2 seconds
        assert rect.x == 100  # 50 + 25*2
        assert rect.y == 80   # 50 + 15*2
    
    def test_object_boundary_collision(self):
        """Test object bouncing off screen boundaries"""
        circle = MovingCircle(10, 10, 5, (255, 255, 255), -50, -50)
        
        # Update should cause bounce off left and top edges
        circle.update(1.0, 800, 600)
        
        # Velocity should be reversed
        assert circle.velocity_x == 50   # Was -50, now positive
        assert circle.velocity_y == 50   # Was -50, now positive
        assert circle.x >= 0  # Should be clamped to screen
        assert circle.y >= 0


if __name__ == "__main__":
    pytest.main([__file__])