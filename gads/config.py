"""
Configuration management for GADS

Handles loading, validation, and management of YAML configuration files
with environment variable overrides and schema validation.
"""

import os
import yaml
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Configuration-related errors"""
    pass


class GADSConfig:
    """Main configuration class for GADS"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration
        
        Args:
            config_path: Path to YAML config file. If None, uses default.yaml
        """
        self.config_path = config_path
        self._config = {}
        self._load_config()
        self._validate_config()
        self._apply_env_overrides()
    
    def _load_config(self):
        """Load configuration from YAML file"""
        if self.config_path is None:
            # Use default config
            default_config_path = Path(__file__).parent / "configs" / "default.yaml"
            self.config_path = str(default_config_path)
        
        if not os.path.exists(self.config_path):
            raise ConfigError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in config file: {e}")
        except Exception as e:
            raise ConfigError(f"Error loading config file: {e}")
    
    def _validate_config(self):
        """Validate configuration structure and values"""
        required_sections = ['run', 'detect', 'output_dir']
        
        for section in required_sections:
            if section not in self._config:
                raise ConfigError(f"Missing required configuration section: {section}")
        
        # Validate run section
        run_config = self._config['run']
        required_run_fields = ['seed', 'fps', 'resolution', 'duration_s']
        for field in required_run_fields:
            if field not in run_config:
                raise ConfigError(f"Missing required field in 'run' section: {field}")
        
        # Validate resolution format
        resolution = run_config['resolution']
        if not isinstance(resolution, list) or len(resolution) != 2:
            raise ConfigError("Resolution must be a list of [width, height]")
        
        if not all(isinstance(x, int) and x > 0 for x in resolution):
            raise ConfigError("Resolution values must be positive integers")
        
        # Validate FPS
        if not isinstance(run_config['fps'], int) or run_config['fps'] <= 0:
            raise ConfigError("FPS must be a positive integer")
        
        # Validate duration
        if not isinstance(run_config['duration_s'], (int, float)) or run_config['duration_s'] <= 0:
            raise ConfigError("Duration must be a positive number")
        
        logger.info("Configuration validation passed")
    
    def _apply_env_overrides(self):
        """Apply environment variable overrides"""
        # Support common environment variable overrides
        env_mappings = {
            'GADS_OUTPUT_DIR': ['output_dir'],
            'GADS_FPS': ['run', 'fps'],
            'GADS_RESOLUTION_WIDTH': ['run', 'resolution', 0],
            'GADS_RESOLUTION_HEIGHT': ['run', 'resolution', 1],
            'GADS_DURATION': ['run', 'duration_s'],
            'GADS_SEED': ['run', 'seed'],
            'GADS_LOG_LEVEL': ['log_level'],
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                self._set_nested_value(config_path, self._convert_env_value(env_value))
                logger.info(f"Applied environment override: {env_var} = {env_value}")
    
    def _set_nested_value(self, path: List[str], value: Any):
        """Set a nested configuration value"""
        current = self._config
        for key in path[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        # Handle special case for resolution array indices
        if isinstance(path[-1], int):
            current[path[-1]] = value
        else:
            current[path[-1]] = value
    
    def _convert_env_value(self, value: str) -> Any:
        """Convert environment variable string to appropriate type"""
        # Try to convert to int
        try:
            return int(value)
        except ValueError:
            pass
        
        # Try to convert to float
        try:
            return float(value)
        except ValueError:
            pass
        
        # Try to convert to boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Return as string
        return value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with dot notation support"""
        keys = key.split('.')
        current = self._config
        
        try:
            for k in keys:
                current = current[k]
            return current
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """Set configuration value with dot notation support"""
        keys = key.split('.')
        current = self._config
        
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        current[keys[-1]] = value
    
    @property
    def run(self) -> Dict[str, Any]:
        """Get run configuration"""
        return self._config.get('run', {})
    
    @property
    def scene(self) -> Dict[str, Any]:
        """Get scene configuration"""
        return self._config.get('scene', {})
    
    @property
    def inject(self) -> List[Dict[str, Any]]:
        """Get injection configuration"""
        return self._config.get('inject', [])
    
    @property
    def detect(self) -> Dict[str, Any]:
        """Get detection configuration"""
        return self._config.get('detect', {})
    
    @property
    def output_dir(self) -> str:
        """Get output directory"""
        return self._config.get('output_dir', './runs/default')
    
    @property
    def performance(self) -> Dict[str, Any]:
        """Get performance configuration"""
        return self._config.get('performance', {})
    
    def save(self, path: str):
        """Save current configuration to file"""
        try:
            with open(path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {path}")
        except Exception as e:
            raise ConfigError(f"Error saving configuration: {e}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary"""
        return self._config.copy()


def load_config(config_path: Optional[str] = None) -> GADSConfig:
    """
    Load GADS configuration
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        GADSConfig instance
    """
    return GADSConfig(config_path)