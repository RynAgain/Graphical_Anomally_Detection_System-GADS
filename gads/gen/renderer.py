"""
Pygame-based rendering engine for synthetic graphics generation

Provides deterministic scene rendering with support for multiple resolutions,
UI overlays, and moving objects for anomaly injection testing.
"""

import pygame
import numpy as np
import random
import math
import time
from typing import Tuple, List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class RenderObject:
    """Base class for renderable objects"""
    
    def __init__(self, x: float, y: float, color: Tuple[int, int, int]):
        self.x = x
        self.y = y
        self.color = color
        self.velocity_x = 0.0
        self.velocity_y = 0.0
    
    def update(self, dt: float, screen_width: int, screen_height: int):
        """Update object position and state"""
        self.x += self.velocity_x * dt
        self.y += self.velocity_y * dt
        
        # Bounce off screen edges
        if self.x < 0 or self.x > screen_width:
            self.velocity_x *= -1
            self.x = max(0, min(screen_width, self.x))
        
        if self.y < 0 or self.y > screen_height:
            self.velocity_y *= -1
            self.y = max(0, min(screen_height, self.y))
    
    def render(self, surface: pygame.Surface):
        """Render object to surface - to be implemented by subclasses"""
        pass


class MovingCircle(RenderObject):
    """A moving circular object"""
    
    def __init__(self, x: float, y: float, radius: int, color: Tuple[int, int, int], 
                 velocity_x: float = 0.0, velocity_y: float = 0.0):
        super().__init__(x, y, color)
        self.radius = radius
        self.velocity_x = velocity_x
        self.velocity_y = velocity_y
    
    def render(self, surface: pygame.Surface):
        """Render circle to surface"""
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), self.radius)


class MovingRectangle(RenderObject):
    """A moving rectangular object"""
    
    def __init__(self, x: float, y: float, width: int, height: int, 
                 color: Tuple[int, int, int], velocity_x: float = 0.0, velocity_y: float = 0.0):
        super().__init__(x, y, color)
        self.width = width
        self.height = height
        self.velocity_x = velocity_x
        self.velocity_y = velocity_y
    
    def render(self, surface: pygame.Surface):
        """Render rectangle to surface"""
        rect = pygame.Rect(int(self.x), int(self.y), self.width, self.height)
        pygame.draw.rect(surface, self.color, rect)


class UIOverlay:
    """Simple UI overlay for testing UI-related anomalies"""
    
    def __init__(self, screen_width: int, screen_height: int):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.font = None
        self._init_font()
    
    def _init_font(self):
        """Initialize font for text rendering"""
        try:
            self.font = pygame.font.Font(None, 36)
        except pygame.error:
            # Fallback if no font available
            self.font = None
    
    def render(self, surface: pygame.Surface, frame_count: int, fps: float):
        """Render UI overlay"""
        # Draw HUD background
        hud_rect = pygame.Rect(10, 10, 200, 80)
        pygame.draw.rect(surface, (0, 0, 0, 128), hud_rect)
        pygame.draw.rect(surface, (255, 255, 255), hud_rect, 2)
        
        # Draw text if font is available
        if self.font:
            frame_text = self.font.render(f"Frame: {frame_count}", True, (255, 255, 255))
            fps_text = self.font.render(f"FPS: {fps:.1f}", True, (255, 255, 255))
            
            surface.blit(frame_text, (15, 15))
            surface.blit(fps_text, (15, 45))
        
        # Draw corner markers for scaling detection
        corner_size = 20
        corner_color = (255, 0, 255)  # Magenta for easy detection
        
        # Top-left
        pygame.draw.rect(surface, corner_color, (0, 0, corner_size, corner_size))
        # Top-right
        pygame.draw.rect(surface, corner_color, 
                        (self.screen_width - corner_size, 0, corner_size, corner_size))
        # Bottom-left
        pygame.draw.rect(surface, corner_color, 
                        (0, self.screen_height - corner_size, corner_size, corner_size))
        # Bottom-right
        pygame.draw.rect(surface, corner_color, 
                        (self.screen_width - corner_size, self.screen_height - corner_size, 
                         corner_size, corner_size))


class SyntheticRenderer:
    """Main rendering engine for synthetic graphics generation"""
    
    def __init__(self, width: int, height: int, seed: int = 42, headless: bool = True):
        """
        Initialize renderer
        
        Args:
            width: Screen width in pixels
            height: Screen height in pixels
            seed: Random seed for deterministic generation
            headless: If True, run without display window
        """
        self.width = width
        self.height = height
        self.seed = seed
        self.headless = headless
        
        # Initialize pygame
        pygame.init()
        if headless:
            # Use dummy video driver for headless operation
            import os
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
        
        # Create display surface
        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("GADS Synthetic Renderer")
        
        # Initialize random seed
        random.seed(seed)
        np.random.seed(seed)
        
        # Scene objects
        self.objects: List[RenderObject] = []
        self.ui_overlay = UIOverlay(width, height)
        self.background_color = (64, 128, 192)  # Default blue background
        
        # Timing
        self.clock = pygame.time.Clock()
        self.frame_count = 0
        self.start_time = time.time()
        
        logger.info(f"Initialized synthetic renderer: {width}x{height}, seed={seed}, headless={headless}")
    
    def set_background_color(self, color: Tuple[int, int, int]):
        """Set background color"""
        self.background_color = color
    
    def add_moving_objects(self, count: int):
        """Add random moving objects to the scene"""
        for i in range(count):
            # Random position
            x = random.randint(50, self.width - 50)
            y = random.randint(50, self.height - 50)
            
            # Random color
            color = (
                random.randint(100, 255),
                random.randint(100, 255),
                random.randint(100, 255)
            )
            
            # Random velocity
            velocity_x = random.uniform(-100, 100)  # pixels per second
            velocity_y = random.uniform(-100, 100)
            
            # Randomly choose object type
            if random.choice([True, False]):
                # Circle
                radius = random.randint(10, 30)
                obj = MovingCircle(x, y, radius, color, velocity_x, velocity_y)
            else:
                # Rectangle
                width = random.randint(20, 60)
                height = random.randint(20, 60)
                obj = MovingRectangle(x, y, width, height, color, velocity_x, velocity_y)
            
            self.objects.append(obj)
        
        logger.info(f"Added {count} moving objects to scene")
    
    def clear_objects(self):
        """Clear all objects from scene"""
        self.objects.clear()
    
    def render_frame(self, enable_ui: bool = True) -> np.ndarray:
        """
        Render a single frame
        
        Args:
            enable_ui: Whether to render UI overlay
            
        Returns:
            Frame as numpy array (H, W, 3) in RGB format
        """
        # Clear screen
        self.screen.fill(self.background_color)
        
        # Calculate delta time
        current_time = time.time()
        if self.frame_count == 0:
            dt = 1.0 / 60.0  # Assume 60 FPS for first frame
        else:
            dt = current_time - self.last_frame_time
        
        self.last_frame_time = current_time
        
        # Update and render objects
        for obj in self.objects:
            obj.update(dt, self.width, self.height)
            obj.render(self.screen)
        
        # Render UI overlay
        if enable_ui:
            elapsed_time = current_time - self.start_time
            fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
            self.ui_overlay.render(self.screen, self.frame_count, fps)
        
        # Convert pygame surface to numpy array
        frame_array = pygame.surfarray.array3d(self.screen)
        # Pygame uses (width, height, channels), we want (height, width, channels)
        frame_array = np.transpose(frame_array, (1, 0, 2))
        
        self.frame_count += 1
        
        return frame_array
    
    def render_sequence(self, duration_s: float, fps: int, enable_ui: bool = True) -> List[np.ndarray]:
        """
        Render a sequence of frames
        
        Args:
            duration_s: Duration in seconds
            fps: Target frames per second
            enable_ui: Whether to render UI overlay
            
        Returns:
            List of frames as numpy arrays
        """
        total_frames = int(duration_s * fps)
        frames = []
        
        logger.info(f"Rendering {total_frames} frames at {fps} FPS for {duration_s}s")
        
        frame_time = 1.0 / fps
        
        for frame_idx in range(total_frames):
            frame_start = time.time()
            
            frame = self.render_frame(enable_ui)
            frames.append(frame)
            
            # Maintain consistent timing
            frame_elapsed = time.time() - frame_start
            sleep_time = frame_time - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            
            if frame_idx % 60 == 0:  # Log every second
                logger.debug(f"Rendered frame {frame_idx}/{total_frames}")
        
        logger.info(f"Completed rendering {len(frames)} frames")
        return frames
    
    def get_frame_as_surface(self) -> pygame.Surface:
        """Get current frame as pygame surface"""
        return self.screen.copy()
    
    def cleanup(self):
        """Clean up pygame resources"""
        pygame.quit()
        logger.info("Renderer cleanup completed")


def create_renderer(config: Dict[str, Any]) -> SyntheticRenderer:
    """
    Create renderer from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        SyntheticRenderer instance
    """
    run_config = config.get('run', {})
    scene_config = config.get('scene', {})
    
    width, height = run_config.get('resolution', [1280, 720])
    seed = run_config.get('seed', 42)
    
    renderer = SyntheticRenderer(width, height, seed, headless=True)
    
    # Configure background
    bg_color = scene_config.get('background_color', [64, 128, 192])
    renderer.set_background_color(tuple(bg_color))
    
    # Add moving objects if enabled
    if scene_config.get('enable_moving_objects', True):
        object_count = scene_config.get('object_count', 5)
        renderer.add_moving_objects(object_count)
    
    return renderer