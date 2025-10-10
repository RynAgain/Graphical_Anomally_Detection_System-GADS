"""
Tests for GADS test generation runner
"""

import pytest
import tempfile
import os
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from gads.gen.runner import TestRunner, main
from gads.config import GADSConfig
from gads import AnomalyTypes, Severity


class TestTestRunner:
    """Test cases for TestRunner class"""
    
    def create_test_config(self, output_dir: str) -> GADSConfig:
        """Create a test configuration"""
        config_dict = {
            'run': {
                'seed': 42,
                'fps': 10,  # Low FPS for faster testing
                'resolution': [160, 120],  # Small resolution for faster testing
                'duration_s': 1.0  # Short duration
            },
            'scene': {
                'background_color': [100, 100, 100],
                'enable_ui_overlay': True,
                'enable_moving_objects': True,
                'object_count': 2
            },
            'inject': [
                {
                    'type': AnomalyTypes.SYS_BLACK,
                    'start_s': 0.3,
                    'duration_s': 0.2,
                    'severity': Severity.HIGH,
                    'params': {}
                }
            ],
            'detect': {
                'frame_stack': 4
            },
            'output_dir': output_dir,
            'log_level': 'DEBUG'
        }
        
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(config_dict, f)
            temp_config_path = f.name
        
        try:
            config = GADSConfig(temp_config_path)
            return config
        finally:
            os.unlink(temp_config_path)
    
    def test_runner_initialization(self):
        """Test runner initialization"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            assert runner.config == config
            assert runner.output_dir == Path(temp_dir)
            assert runner.renderer is None
            assert runner.injection_pipeline is None
            assert runner.ground_truth_logger is None
            
            # Check that output directory was created
            assert runner.output_dir.exists()
    
    def test_runner_setup(self):
        """Test runner component setup"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            runner.setup()
            
            # Check that all components were created
            assert runner.renderer is not None
            assert runner.injection_pipeline is not None
            assert runner.ground_truth_logger is not None
            
            # Check renderer configuration
            assert runner.renderer.width == 160
            assert runner.renderer.height == 120
            assert runner.renderer.seed == 42
            
            # Check injection pipeline
            assert len(runner.injection_pipeline.injectors) == 1
            assert runner.injection_pipeline.frame_rate == 10
            
            # Cleanup
            runner.cleanup()
    
    def test_generate_frames(self):
        """Test frame generation"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            runner.setup()
            
            # Generate frames without saving to speed up test
            frames = runner.generate_frames(save_frames=False, save_screenshots=False)
            
            # Should generate 10 frames (1 second at 10 FPS)
            assert len(frames) == 10
            
            # Check frame properties
            for frame in frames:
                assert frame.shape == (120, 160, 3)  # (height, width, channels)
                assert frame.dtype == 'uint8'
            
            # Check that ground truth events were logged
            assert runner.ground_truth_logger.get_event_count() > 0
            
            # Cleanup
            runner.cleanup()
    
    def test_generate_frames_with_saving(self):
        """Test frame generation with file saving"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            runner.setup()
            
            # Generate frames with saving
            frames = runner.generate_frames(save_frames=True, save_screenshots=True)
            
            # Check that frames directory was created
            frames_dir = runner.output_dir / 'frames'
            assert frames_dir.exists()
            
            # Check that frame files were created
            frame_files = list(frames_dir.glob('frame_*.png'))
            assert len(frame_files) == len(frames)
            
            # Check that screenshots directory was created (may be empty if no anomalies)
            screenshots_dir = runner.output_dir / 'screenshots'
            assert screenshots_dir.exists()
            
            # Check that ground truth file was created
            gt_file = runner.output_dir / 'ground_truth.jsonl'
            assert gt_file.exists()
            
            # Cleanup
            runner.cleanup()
    
    def test_summary_report_generation(self):
        """Test summary report generation"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            runner.setup()
            runner.generate_frames(save_frames=False, save_screenshots=False)
            
            summary = runner.generate_summary_report()
            
            # Check summary structure
            assert 'run_config' in summary
            assert 'ground_truth' in summary
            assert 'output_dir' in summary
            assert 'generated_at' in summary
            assert 'injection_pipeline' in summary
            
            # Check run config
            run_config = summary['run_config']
            assert run_config['duration_s'] == 1.0
            assert run_config['fps'] == 10
            assert run_config['resolution'] == [160, 120]
            assert run_config['seed'] == 42
            
            # Check ground truth summary
            gt_summary = summary['ground_truth']
            assert 'total_events' in gt_summary
            assert gt_summary['total_events'] > 0  # Should have black screen events
            
            # Cleanup
            runner.cleanup()
    
    def test_save_summary_report(self):
        """Test saving summary report to file"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            runner.setup()
            runner.generate_frames(save_frames=False, save_screenshots=False)
            
            # Save summary report
            runner.save_summary_report()
            
            # Check that summary file was created
            summary_file = runner.output_dir / 'run_summary.json'
            assert summary_file.exists()
            
            # Load and validate summary
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            
            assert 'run_config' in summary
            assert 'ground_truth' in summary
            
            # Cleanup
            runner.cleanup()
    
    def test_full_run(self):
        """Test complete run process"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            # Run complete process
            summary = runner.run(save_frames=True, save_screenshots=True)
            
            # Check that summary was returned
            assert isinstance(summary, dict)
            assert 'run_config' in summary
            assert 'ground_truth' in summary
            
            # Check that all expected files were created
            assert (runner.output_dir / 'ground_truth.jsonl').exists()
            assert (runner.output_dir / 'run_summary.json').exists()
            assert (runner.output_dir / 'generation.log').exists()
            assert (runner.output_dir / 'frames').exists()
            assert (runner.output_dir / 'screenshots').exists()
            
            # Check frame files
            frame_files = list((runner.output_dir / 'frames').glob('frame_*.png'))
            assert len(frame_files) == 10  # 1 second at 10 FPS
    
    def test_run_without_saving_frames(self):
        """Test run without saving individual frames"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = self.create_test_config(temp_dir)
            runner = TestRunner(config)
            
            # Run without saving frames
            summary = runner.run(save_frames=False, save_screenshots=False)
            
            # Check that summary was returned
            assert isinstance(summary, dict)
            
            # Check that ground truth and summary files were still created
            assert (runner.output_dir / 'ground_truth.jsonl').exists()
            assert (runner.output_dir / 'run_summary.json').exists()
            
            # Check that frames directory was not created or is empty
            frames_dir = runner.output_dir / 'frames'
            if frames_dir.exists():
                frame_files = list(frames_dir.glob('frame_*.png'))
                assert len(frame_files) == 0
    
    def test_run_with_no_anomalies(self):
        """Test run with no anomaly injection"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create config without anomalies
            config_dict = {
                'run': {
                    'seed': 42,
                    'fps': 5,
                    'resolution': [100, 100],
                    'duration_s': 0.5
                },
                'scene': {
                    'enable_moving_objects': False
                },
                'inject': [],  # No anomalies
                'detect': {},
                'output_dir': temp_dir
            }
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
                import yaml
                yaml.dump(config_dict, f)
                temp_config_path = f.name
            
            try:
                config = GADSConfig(temp_config_path)
                runner = TestRunner(config)
                
                summary = runner.run(save_frames=False, save_screenshots=False)
                
                # Should complete successfully with no events
                assert summary['ground_truth']['total_events'] == 0
                
            finally:
                os.unlink(temp_config_path)


class TestMainFunction:
    """Test cases for main CLI function"""
    
    @patch('sys.argv', ['gads-generate', '--help'])
    def test_main_help(self):
        """Test main function help"""
        with pytest.raises(SystemExit):
            main()
    
    @patch('gads.gen.runner.TestRunner')
    @patch('gads.gen.runner.load_config')
    def test_main_basic_run(self, mock_load_config, mock_test_runner):
        """Test basic main function execution"""
        # Mock configuration
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        # Mock runner
        mock_runner_instance = MagicMock()
        mock_runner_instance.run.return_value = {
            'output_dir': '/tmp/test',
            'run_config': {'duration_s': 1.0, 'fps': 60},
            'ground_truth': {'total_events': 5}
        }
        mock_test_runner.return_value = mock_runner_instance
        
        # Test with minimal arguments
        with patch('sys.argv', ['gads-generate']):
            result = main()
            
            assert result == 0
            mock_load_config.assert_called_once_with(None)
            mock_test_runner.assert_called_once_with(mock_config)
            mock_runner_instance.run.assert_called_once()
    
    @patch('gads.gen.runner.TestRunner')
    @patch('gads.gen.runner.load_config')
    def test_main_with_overrides(self, mock_load_config, mock_test_runner):
        """Test main function with command-line overrides"""
        # Mock configuration
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        # Mock runner
        mock_runner_instance = MagicMock()
        mock_runner_instance.run.return_value = {
            'output_dir': '/tmp/test',
            'run_config': {'duration_s': 2.0, 'fps': 30},
            'ground_truth': {'total_events': 3}
        }
        mock_test_runner.return_value = mock_runner_instance
        
        # Test with overrides
        test_args = [
            'gads-generate',
            '--duration', '2.0',
            '--fps', '30',
            '--seed', '123',
            '--output-dir', '/tmp/custom',
            '--no-frames',
            '--verbose'
        ]
        
        with patch('sys.argv', test_args):
            result = main()
            
            assert result == 0
            
            # Check that config overrides were applied
            mock_config.set.assert_any_call('run.duration_s', 2.0)
            mock_config.set.assert_any_call('run.fps', 30)
            mock_config.set.assert_any_call('run.seed', 123)
            mock_config.set.assert_any_call('output_dir', '/tmp/custom')
            mock_config.set.assert_any_call('log_level', 'DEBUG')
            
            # Check that runner was called with correct parameters
            mock_runner_instance.run.assert_called_once_with(
                save_frames=False,  # --no-frames
                save_screenshots=True
            )
    
    @patch('gads.gen.runner.load_config')
    def test_main_config_error(self, mock_load_config):
        """Test main function with configuration error"""
        # Mock configuration loading error
        mock_load_config.side_effect = Exception("Config error")
        
        with patch('sys.argv', ['gads-generate']):
            result = main()
            
            assert result == 1  # Should return error code
    
    @patch('gads.gen.runner.TestRunner')
    @patch('gads.gen.runner.load_config')
    def test_main_runner_error(self, mock_load_config, mock_test_runner):
        """Test main function with runner error"""
        # Mock configuration
        mock_config = MagicMock()
        mock_load_config.return_value = mock_config
        
        # Mock runner error
        mock_runner_instance = MagicMock()
        mock_runner_instance.run.side_effect = Exception("Runner error")
        mock_test_runner.return_value = mock_runner_instance
        
        with patch('sys.argv', ['gads-generate']):
            result = main()
            
            assert result == 1  # Should return error code


if __name__ == "__main__":
    pytest.main([__file__])