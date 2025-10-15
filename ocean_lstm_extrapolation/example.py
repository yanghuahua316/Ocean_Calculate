#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Example usage of Ocean LSTM Extrapolation system

This script demonstrates how to use the system with your own data.
"""

from config import Config
from main import OptimizedTemperatureChangeLSTMExtrapolator


def main():
    """Run example extrapolation"""

    # Create custom configuration
    config = Config()

    # Modify file paths for your data
    config.FILE_PATHS = {
        'temp_2008': 'path/to/your/temperature_2008.nc',
        'temp_2024': 'path/to/your/temperature_2024.nc',
        'salt_2008': 'path/to/your/salinity_2008.nc',
        'salt_2024': 'path/to/your/salinity_2024.nc',
        'temp_output': 'output/temperature_extrapolated.nc',
        'salt_output': 'output/salinity_extrapolated.nc'
    }

    # Optionally modify other parameters
    config.TARGET_DEPTH = 10000  # Target extrapolation depth (m)
    config.DEPTH_INTERVAL = 100  # Depth interval (m)
    config.NUM_EPOCHS = 100      # Training epochs
    config.BATCH_SIZE = 64       # Batch size

    # Create extrapolator with custom config
    extrapolator = OptimizedTemperatureChangeLSTMExtrapolator(config=config)

    # Run the complete pipeline
    print("Starting ocean data extrapolation...")
    extrapolator.run()

    print("\nExtrapolation completed successfully!")
    print(f"Temperature output: {config.FILE_PATHS['temp_output']}")
    print(f"Salinity output: {config.FILE_PATHS['salt_output']}")


if __name__ == "__main__":
    main()
