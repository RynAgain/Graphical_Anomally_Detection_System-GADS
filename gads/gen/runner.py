"""
Test generation runner for GADS

Main orchestrator that combines rendering, anomaly injection, and ground truth
logging to generate synthetic test data with controlled anomalies.
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
from PIL import Image
import argparse

from gads.config import GADSConfig, load_config
from gads.gen.renderer import SyntheticRenderer, create_renderer
from gads.gen.injectors import AnomalyInjectionPipeline, create_pipeline_from_config
from gads.gen.ground_truth import GroundTruthLogger

logger = logging.getLogger(__name__)


class TestRunner:
    """Main test generation runner"""
    
    def __init__(self, config: GADSConfig):
        """
        Initialize test runner
        
        Args:
            config: GADS configuration object
        """
        self.config = config
        self.renderer: Optional[SyntheticRenderer] = None
        self.injection_pipeline: Optional[AnomalyInjectionPipeline] = None
        self.ground_truth_logger: Optional[GroundTruthLogger] = None
        self.output_dir = Path(config.output_dir)
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        logger.info(f"Initialized test runner with output dir: {self.output_dir}")
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_level = self.config.get('log_level', 'INFO')
        log_file = self.output_dir / 'generation.log'
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def setup(self):
        """Setup all components for test generation"""
        logger.info("Setting up test generation components...")
        
        # Create renderer
        self.renderer = create_renderer(self.config.to_dict())
        logger.info(f"Created renderer: {self.renderer.width}x{self.renderer.height}")
        
        # Create injection pipeline
        inject_config = self.config.inject
        fps = self.config.run['fps']
        
        if inject_config:
            self.injection_pipeline = create_pipeline_from_config(inject_config, fps)
            logger.info(f"Created injection pipeline with {len(self.injection_pipeline.injectors)} injectors")
        else:
            self.injection_pipeline = AnomalyInjectionPipeline()
            self.injection_pipeline.set_frame_rate(fps)
            logger.info("Created empty injection pipeline (no anomalies configured)")
        
        # Create ground truth logger
        ground_truth_file = self.output_dir / 'ground_truth.jsonl'
        self.ground_truth_logger = GroundTruthLogger(
            str(ground_truth_file), 
            fps=fps,
            start_time=time.time()
        )
        logger.info(f"Created ground truth logger: {ground_truth_file}")
        
        logger.info("Setup completed successfully")
    
    def generate_frames(self, save_frames: bool = True, 
                       save_screenshots: bool = True) -> List[np.ndarray]:
        """
        Generate frame sequence with anomaly injection
        
        Args:
            save_frames: Whether to save frames as PNG files
            save_screenshots: Whether to save screenshots on anomaly events
            
        Returns:
            List of generated frames
        """
        if not self.renderer or not self.injection_pipeline or not self.ground_truth_logger:
            raise RuntimeError("Components not setup. Call setup() first.")
        
        run_config = self.config.run
        duration_s = run_config['duration_s']
        fps = run_config['fps']
        enable_ui = self.config.scene.get('enable_ui_overlay', True)
        
        total_frames = int(duration_s * fps)
        frames = []
        
        logger.info(f"Starting frame generation: {total_frames} frames at {fps} FPS")
        
        # Create frames directory if saving
        if save_frames:
            frames_dir = self.output_dir / 'frames'
            frames_dir.mkdir(exist_ok=True)
        
        # Create screenshots directory if saving
        if save_screenshots:
            screenshots_dir = self.output_dir / 'screenshots'
            screenshots_dir.mkdir(exist_ok=True)
        
        start_time = time.time()
        
        for frame_idx in range(total_frames):
            frame_start_time = time.time()
            
            # Render base frame
            frame = self.renderer.render_frame(enable_ui=enable_ui)
            
            # Calculate timestamp
            timestamp = frame_idx / fps
            
            # Apply anomaly injection
            modified_frame, ground_truth_events = self.injection_pipeline.inject_frame(
                frame, frame_idx, timestamp
            )
            
            # Log ground truth events
            if ground_truth_events:
                self.ground_truth_logger.log_frame_events(
                    ground_truth_events, frame_idx, timestamp
                )
                
                # Save screenshots for anomaly events if requested
                if save_screenshots:
                    for event in ground_truth_events:
                        screenshot_name = f"frame_{frame_idx:06d}_{event['type']}.png"
                        screenshot_path = screenshots_dir / screenshot_name
                        self._save_frame_as_image(modified_frame, screenshot_path)
                        logger.debug(f"Saved screenshot: {screenshot_name}")
            
            # Save frame if requested
            if save_frames:
                frame_name = f"frame_{frame_idx:06d}.png"
                frame_path = frames_dir / frame_name
                self._save_frame_as_image(modified_frame, frame_path)
            
            frames.append(modified_frame)
            
            # Progress logging
            if frame_idx % fps == 0:  # Log every second
                elapsed = time.time() - start_time
                progress = (frame_idx + 1) / total_frames * 100
                fps_actual = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                logger.info(f"Progress: {progress:.1f}% ({frame_idx + 1}/{total_frames}), "
                           f"Actual FPS: {fps_actual:.1f}")
            
            # Frame timing control (optional - for real-time generation)
            frame_time = 1.0 / fps
            frame_elapsed = time.time() - frame_start_time
            sleep_time = frame_time - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        total_elapsed = time.time() - start_time
        actual_fps = total_frames / total_elapsed
        
        logger.info(f"Frame generation completed: {total_frames} frames in {total_elapsed:.2f}s "
                   f"(avg {actual_fps:.1f} FPS)")
        
        return frames
    
    def _save_frame_as_image(self, frame: np.ndarray, path: Path):
        """
        Save frame as PNG image
        
        Args:
            frame: Frame array (H, W, 3) in RGB format
            path: Output file path
        """
        try:
            # Convert numpy array to PIL Image
            image = Image.fromarray(frame.astype(np.uint8), 'RGB')
            image.save(path, 'PNG')
        except Exception as e:
            logger.error(f"Failed to save frame {path}: {e}")
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """
        Generate summary report of the test run
        
        Returns:
            Dictionary containing run summary
        """
        if not self.ground_truth_logger:
            return {"error": "Ground truth logger not initialized"}
        
        # Get ground truth summary
        gt_summary = self.ground_truth_logger.get_event_summary()
        
        # Add run configuration info
        run_config = self.config.run
        
        summary = {
            "run_config": {
                "duration_s": run_config['duration_s'],
                "fps": run_config['fps'],
                "resolution": run_config['resolution'],
                "seed": run_config['seed']
            },
            "ground_truth": gt_summary,
            "output_dir": str(self.output_dir),
            "generated_at": time.time()
        }
        
        # Add injection pipeline info
        if self.injection_pipeline:
            summary["injection_pipeline"] = {
                "injector_count": len(self.injection_pipeline.injectors),
                "injector_types": [inj.anomaly_type for inj in self.injection_pipeline.injectors]
            }
        
        return summary
    
    def save_summary_report(self, summary: Optional[Dict[str, Any]] = None):
        """
        Save summary report to JSON file
        
        Args:
            summary: Summary data (generated if None)
        """
        if summary is None:
            summary = self.generate_summary_report()
        
        summary_file = self.output_dir / 'run_summary.json'
        
        try:
            import json
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2)
            
            logger.info(f"Saved run summary: {summary_file}")
            
        except Exception as e:
            logger.error(f"Failed to save summary report: {e}")
    
    def run(self, save_frames: bool = True, save_screenshots: bool = True) -> Dict[str, Any]:
        """
        Run complete test generation process
        
        Args:
            save_frames: Whether to save all frames as PNG files
            save_screenshots: Whether to save screenshots on anomaly events
            
        Returns:
            Summary report of the run
        """
        logger.info("Starting test generation run...")
        
        try:
            # Setup components
            self.setup()
            
            # Generate frames
            frames = self.generate_frames(save_frames, save_screenshots)
            
            # Generate and save summary
            summary = self.generate_summary_report()
            self.save_summary_report(summary)
            
            logger.info(f"Test generation completed successfully. "
                       f"Generated {len(frames)} frames with "
                       f"{summary['ground_truth']['total_events']} anomaly events.")
            
            return summary
            
        except Exception as e:
            logger.error(f"Test generation failed: {e}")
            raise
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        logger.info("Cleaning up resources...")
        
        if self.ground_truth_logger:
            self.ground_truth_logger.finalize()
        
        if self.renderer:
            self.renderer.cleanup()
        
        logger.info("Cleanup completed")


def main():
    """Main entry point for command-line usage"""
    parser = argparse.ArgumentParser(description='GADS Test Generation Runner')
    parser.add_argument('--config', '-c', type=str, 
                       help='Path to configuration file (uses default if not specified)')
    parser.add_argument('--output-dir', '-o', type=str,
                       help='Output directory (overrides config)')
    parser.add_argument('--no-frames', action='store_true',
                       help='Do not save individual frames (saves space)')
    parser.add_argument('--no-screenshots', action='store_true',
                       help='Do not save anomaly screenshots')
    parser.add_argument('--duration', '-d', type=float,
                       help='Override duration in seconds')
    parser.add_argument('--fps', type=int,
                       help='Override frame rate')
    parser.add_argument('--seed', type=int,
                       help='Override random seed')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = load_config(args.config)
        logger.info(f"Loaded configuration from: {args.config or 'default'}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return 1
    
    # Apply command-line overrides
    if args.output_dir:
        config.set('output_dir', args.output_dir)
    
    if args.duration:
        config.set('run.duration_s', args.duration)
    
    if args.fps:
        config.set('run.fps', args.fps)
    
    if args.seed:
        config.set('run.seed', args.seed)
    
    if args.verbose:
        config.set('log_level', 'DEBUG')
    
    # Create and run test runner
    try:
        runner = TestRunner(config)
        summary = runner.run(
            save_frames=not args.no_frames,
            save_screenshots=not args.no_screenshots
        )
        
        print(f"\nTest generation completed successfully!")
        print(f"Output directory: {summary['output_dir']}")
        print(f"Generated frames: {summary['run_config']['duration_s'] * summary['run_config']['fps']:.0f}")
        print(f"Anomaly events: {summary['ground_truth']['total_events']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Test generation failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())