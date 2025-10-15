#!/usr/bin/env python
"""
Main entry point for Ocean Thermal Expansion Calculator

This script runs ocean thermal expansion analysis using GPU-accelerated
computation with hardcoded configuration paths.

Usage:
    python main.py
    python main.py --output custom_output/
    python main.py --log-level DEBUG

Example:
    python main.py
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from ocean_thermal_expansion.config import Config, DataPaths, ComputeConfig, OutputConfig
from ocean_thermal_expansion.orchestration import ThermalExpansionAnalyzer

logger = logging.getLogger(__name__)


def create_config(output_dir=None, log_level=None):
    """Create configuration with hardcoded data paths

    Args:
        output_dir: Optional output directory override
        log_level: Optional log level override

    Returns:
        Configuration object
    """
    data_paths = DataPaths(
        gebco_file=Path("your_path"),
        temp_2008_file=Path("your_path"),
        temp_2024_file=Path("your_path"),
        salt_2008_file=Path("your_path"),
        salt_2024_file=Path("your_path")
    )

    compute_config = ComputeConfig(
        device_ids=[0, 1],
        use_mixed_precision=True,
        batch_size=8,
        max_workers=2,
        earth_radius=6371000.0
    )

    output_config = OutputConfig(
        output_dir=Path(output_dir) if output_dir else Path("./GEBCO_new/"),
        save_intermediate=False,
        generate_plots=True,
        csv_output=True
    )

    config = Config(
        data_paths=data_paths,
        compute=compute_config,
        output=output_config,
        log_level=log_level if log_level else 'INFO',
        log_file=Path("./ocean_thermal_expansion.log")
    )

    return config


def parse_arguments():
    """Parse command line arguments

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Ocean Thermal Expansion Calculator - GPU Accelerated',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s
  %(prog)s --output custom_output/
  %(prog)s --log-level DEBUG

For more information, see README.md
        """
    )

    parser.add_argument(
        '--output',
        type=Path,
        help='Override output directory (default: ./GEBCO/)'
    )

    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        help='Set log level (default: INFO)'
    )

    parser.add_argument(
        '--version',
        action='version',
        version='Ocean Thermal Expansion Calculator v1.0.0'
    )

    return parser.parse_args()


def run_analysis(output_dir=None, log_level=None):
    """Run thermal expansion analysis

    Args:
        output_dir: Optional output directory override
        log_level: Optional log level override

    Returns:
        Analysis result object

    Raises:
        Exception: If analysis fails
    """
    try:
        config = create_config(output_dir=output_dir, log_level=log_level)

        logger.info(f"Output directory: {config.output.output_dir}")
        logger.info(f"Log level: {config.log_level}")

        analyzer = ThermalExpansionAnalyzer.from_config(config)

        result = analyzer.run()

        return result

    except FileNotFoundError as e:
        logger.error(f"Required file not found: {e}")
        raise
    except ValueError as e:
        logger.error(f"Configuration validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Analysis failed with error: {e}", exc_info=True)
        raise


def main():
    """Main entry point"""
    args = parse_arguments()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    logger.info("=" * 80)
    logger.info("Ocean Thermal Expansion Calculator")
    logger.info("Version: 1.0.0")
    logger.info("=" * 80)

    start_time = time.time()

    try:
        result = run_analysis(
            output_dir=args.output,
            log_level=args.log_level
        )

        elapsed_time = time.time() - start_time

        logger.info("=" * 80)
        logger.info("FINAL RESULTS")
        logger.info("=" * 80)
        logger.info(f"Total volume change: {result.total_volume_change_km3:.4f} km^3")
        logger.info(f"Sea level rise: {result.sea_level_rise_mm:.4f} mm")
        logger.info(f"Ocean surface area: {result.ocean_surface_area_km2:,.2f} km^2")
        logger.info(f"Total execution time: {elapsed_time:.1f} seconds")
        logger.info("=" * 80)
        logger.info("Analysis completed successfully!")

        sys.exit(0)

    except KeyboardInterrupt:
        logger.warning("Analysis interrupted by user")
        sys.exit(130)

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
