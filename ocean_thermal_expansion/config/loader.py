"""Configuration loader - Load from YAML or create defaults"""

import logging
from pathlib import Path
from typing import Optional

import yaml

from .config import Config, DataPaths, ComputeConfig, OutputConfig

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> Config:
    """Load configuration from YAML file

    Args:
        config_path: Path to YAML configuration file

    Returns:
        Configuration object

    Raises:
        FileNotFoundError: Config file not found
        ValueError: Invalid configuration
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info(f"Loading configuration from {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    # Parse data paths
    data_paths = DataPaths(
        gebco_file=Path(config_dict['data']['gebco_file']),
        temp_2008_file=Path(config_dict['data']['temp_2008_file']),
        temp_2024_file=Path(config_dict['data']['temp_2024_file']),
        salt_2008_file=Path(config_dict['data']['salt_2008_file']),
        salt_2024_file=Path(config_dict['data']['salt_2024_file'])
    )

    # Parse compute config
    compute_dict = config_dict.get('compute', {})
    compute_config = ComputeConfig(
        device_ids=compute_dict.get('device_ids'),
        use_mixed_precision=compute_dict.get('use_mixed_precision', True),
        batch_size=compute_dict.get('batch_size', 5),
        max_workers=compute_dict.get('max_workers', 2),
        earth_radius=compute_dict.get('earth_radius', 6371000.0)
    )

    # Parse output config
    output_dict = config_dict.get('output', {})
    output_config = OutputConfig(
        output_dir=Path(output_dict.get('output_dir', 'output')),
        save_intermediate=output_dict.get('save_intermediate', False),
        generate_plots=output_dict.get('generate_plots', True),
        csv_output=output_dict.get('csv_output', True)
    )

    # Parse logging config
    log_level = config_dict.get('logging', {}).get('level', 'INFO')
    log_file_str = config_dict.get('logging', {}).get('file')
    log_file = Path(log_file_str) if log_file_str else None

    # Create config object
    config = Config(
        data_paths=data_paths,
        compute=compute_config,
        output=output_config,
        log_level=log_level,
        log_file=log_file
    )

    # Validate configuration
    config.validate()

    logger.info("Configuration loaded and validated successfully")

    return config


def create_default_config(output_path: Optional[Path] = None) -> str:
    """Create a default configuration YAML template

    Args:
        output_path: Optional path to save the config file

    Returns:
        YAML configuration string
    """
    default_config = """# Ocean Thermal Expansion Calculator Configuration

data:
  gebco_file: "data/gebco_2024_geotiff.tif"
  temp_2008_file: "data/temperature_2008.nc"
  temp_2024_file: "data/temperature_2024.nc"
  salt_2008_file: "data/salinity_2008.nc"
  salt_2024_file: "data/salinity_2024.nc"

compute:
  # GPU device IDs to use (null means use all available GPUs)
  device_ids: null

  # Use mixed precision for memory efficiency
  use_mixed_precision: true

  # Number of depth layers to process in each batch
  batch_size: 5

  # Maximum worker threads for async I/O
  max_workers: 2

  # Earth radius in meters
  earth_radius: 6371000.0

output:
  # Output directory
  output_dir: "output"

  # Save intermediate results
  save_intermediate: false

  # Generate plots
  generate_plots: true

  # Generate CSV output
  csv_output: true

logging:
  # Log level: DEBUG, INFO, WARNING, ERROR
  level: "INFO"

  # Log file path (null means no file logging)
  file: "output/thermal_expansion.log"
"""

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(default_config)

        logger.info(f"Default configuration saved to {output_path}")

    return default_config


def save_config(config: Config, output_path: Path):
    """Save configuration to YAML file

    Args:
        config: Configuration object
        output_path: Path to save the config file
    """
    config_dict = {
        'data': {
            'gebco_file': str(config.data_paths.gebco_file),
            'temp_2008_file': str(config.data_paths.temp_2008_file),
            'temp_2024_file': str(config.data_paths.temp_2024_file),
            'salt_2008_file': str(config.data_paths.salt_2008_file),
            'salt_2024_file': str(config.data_paths.salt_2024_file)
        },
        'compute': {
            'device_ids': config.compute.device_ids,
            'use_mixed_precision': config.compute.use_mixed_precision,
            'batch_size': config.compute.batch_size,
            'max_workers': config.compute.max_workers,
            'earth_radius': config.compute.earth_radius
        },
        'output': {
            'output_dir': str(config.output.output_dir),
            'save_intermediate': config.output.save_intermediate,
            'generate_plots': config.output.generate_plots,
            'csv_output': config.output.csv_output
        },
        'logging': {
            'level': config.log_level,
            'file': str(config.log_file) if config.log_file else None
        }
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Configuration saved to {output_path}")
