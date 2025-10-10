"""
Tests for GADS configuration system
"""

import pytest
import tempfile
import os
from pathlib import Path
import yaml

from gads.config import GADSConfig, ConfigError, load_config


class TestGADSConfig:
    """Test cases for GADSConfig class"""
    
    def test_load_default_config(self):
        """Test loading default configuration"""
        config = GADSConfig()
        
        # Check required sections exist
        assert 'run' in config.to_dict()
        assert 'detect' in config.to_dict()
        assert config.output_dir is not None
        
        # Check run configuration
        run_config = config.run
        assert 'seed' in run_config
        assert 'fps' in run_config
        assert 'resolution' in run_config
        assert 'duration_s' in run_config
        
        # Validate types
        assert isinstance(run_config['seed'], int)
        assert isinstance(run_config['fps'], int)
        assert isinstance(run_config['resolution'], list)
        assert len(run_config['resolution']) == 2
        assert isinstance(run_config['duration_s'], (int, float))
    
    def test_load_custom_config(self):
        """Test loading custom configuration file"""
        custom_config = {
            'run': {
                'seed': 123,
                'fps': 30,
                'resolution': [640, 480],
                'duration_s': 10.0
            },
            'detect': {
                'frame_stack': 8
            },
            'output_dir': './test_output'
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(custom_config, f)
            temp_path = f.name
        
        try:
            config = GADSConfig(temp_path)
            
            assert config.run['seed'] == 123
            assert config.run['fps'] == 30
            assert config.run['resolution'] == [640, 480]
            assert config.detect['frame_stack'] == 8
            assert config.output_dir == './test_output'
        finally:
            os.unlink(temp_path)
    
    def test_config_validation_missing_section(self):
        """Test configuration validation with missing required section"""
        invalid_config = {
            'run': {
                'seed': 42,
                'fps': 60,
                'resolution': [1280, 720],
                'duration_s': 30.0
            }
            # Missing 'detect' and 'output_dir'
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(invalid_config, f)
            temp_path = f.name
        
        try:
            with pytest.raises(ConfigError, match="Missing required configuration section"):
                GADSConfig(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_config_validation_invalid_resolution(self):
        """Test configuration validation with invalid resolution"""
        invalid_config = {
            'run': {
                'seed': 42,
                'fps': 60,
                'resolution': [1280],  # Invalid: only one dimension
                'duration_s': 30.0
            },
            'detect': {},
            'output_dir': './test'
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(invalid_config, f)
            temp_path = f.name
        
        try:
            with pytest.raises(ConfigError, match="Resolution must be a list"):
                GADSConfig(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_get_set_methods(self):
        """Test get and set methods with dot notation"""
        config = GADSConfig()
        
        # Test get with existing key
        fps = config.get('run.fps')
        assert fps is not None
        
        # Test get with non-existing key and default
        non_existing = config.get('non.existing.key', 'default_value')
        assert non_existing == 'default_value'
        
        # Test set
        config.set('test.nested.value', 42)
        assert config.get('test.nested.value') == 42
    
    def test_environment_overrides(self):
        """Test environment variable overrides"""
        # Set environment variables
        os.environ['GADS_FPS'] = '120'
        os.environ['GADS_OUTPUT_DIR'] = '/tmp/gads_test'
        
        try:
            config = GADSConfig()
            
            # Check if environment overrides were applied
            assert config.run['fps'] == 120
            assert config.output_dir == '/tmp/gads_test'
        finally:
            # Clean up environment variables
            os.environ.pop('GADS_FPS', None)
            os.environ.pop('GADS_OUTPUT_DIR', None)
    
    def test_save_config(self):
        """Test saving configuration to file"""
        config = GADSConfig()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            config.save(temp_path)
            
            # Load saved config and verify
            saved_config = GADSConfig(temp_path)
            assert saved_config.run['seed'] == config.run['seed']
            assert saved_config.run['fps'] == config.run['fps']
        finally:
            os.unlink(temp_path)
    
    def test_load_config_function(self):
        """Test the load_config convenience function"""
        config = load_config()
        assert isinstance(config, GADSConfig)
        assert config.run is not None
    
    def test_nonexistent_config_file(self):
        """Test loading non-existent configuration file"""
        with pytest.raises(ConfigError, match="Configuration file not found"):
            GADSConfig("/path/that/does/not/exist.yaml")
    
    def test_invalid_yaml_file(self):
        """Test loading invalid YAML file"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [unclosed")
            temp_path = f.name
        
        try:
            with pytest.raises(ConfigError, match="Invalid YAML"):
                GADSConfig(temp_path)
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    pytest.main([__file__])