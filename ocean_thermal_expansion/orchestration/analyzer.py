"""Main analyzer - Orchestrates the entire thermal expansion analysis"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import Config
from ..compute import (
    GPUManager,
    GPUInterpolator,
    VolumeCalculator,
    ThermalExpansionCalculator
)
from ..data import load_all_data, AnalysisResult
from ..output import ResultWriter, CSVWriter, Visualizer
from ..utils import setup_logging, MemoryMonitor, TimePredictor
from .processor import DepthLayerProcessor

logger = logging.getLogger(__name__)


class ThermalExpansionAnalyzer:
    """Main thermal expansion analyzer - Orchestrates entire workflow"""

    def __init__(self, config: Config):
        """Initialize analyzer

        Args:
            config: Configuration object
        """
        self.config = config

        # Setup logging
        log_level = getattr(logging, config.log_level.upper())
        setup_logging(config.log_file, level=log_level)

        logger.info("Initializing Thermal Expansion Analyzer")

        # Initialize GPU manager
        self.gpu_manager = GPUManager(config.compute.device_ids)
        logger.info(f"Initialized {self.gpu_manager.device_count} GPU(s)")

        # Initialize compute components
        self.interpolator = GPUInterpolator(
            use_mixed_precision=config.compute.use_mixed_precision
        )
        self.volume_calc = VolumeCalculator(
            earth_radius=config.compute.earth_radius
        )
        self.thermal_calc = ThermalExpansionCalculator()

        # Initialize processor
        self.processor = DepthLayerProcessor(
            self.interpolator,
            self.volume_calc,
            self.thermal_calc
        )

        # Initialize output components
        self.result_writer = ResultWriter(config.output.output_dir)
        self.csv_writer = CSVWriter(config.output.output_dir)
        if config.output.generate_plots:
            self.visualizer = Visualizer(config.output.output_dir)
        else:
            self.visualizer = None

        # Initialize memory monitor
        self.memory_monitor = MemoryMonitor()

        logger.info("Analyzer initialization complete")

    @classmethod
    def from_config(cls, config: Config) -> 'ThermalExpansionAnalyzer':
        """Create analyzer from configuration

        Args:
            config: Configuration object

        Returns:
            Analyzer instance
        """
        return cls(config)

    def run(self) -> AnalysisResult:
        """Run complete thermal expansion analysis

        Returns:
            Analysis result
        """
        start_time = time.time()

        logger.info("=" * 70)
        logger.info("Starting Ocean Thermal Expansion Analysis")
        logger.info("=" * 70)

        # Load data
        logger.info("Loading data...")
        gebco_data, ocean_data = load_all_data(
            self.config.data_paths.gebco_file,
            self.config.data_paths.temp_2008_file,
            self.config.data_paths.temp_2024_file,
            self.config.data_paths.salt_2008_file,
            self.config.data_paths.salt_2024_file
        )

        logger.info("Data loading complete")
        self.memory_monitor.log_memory_status()

        # Calculate ocean surface area
        ocean_surface_area_m2 = np.sum(
            gebco_data.ocean_mask *
            gebco_data.base_area *
            gebco_data.lat_corrections[:, np.newaxis]
        )
        ocean_surface_area_km2 = ocean_surface_area_m2 / 1e6

        logger.info(f"Ocean surface area: {ocean_surface_area_km2:,.2f} km²")

        # Get depth layers
        depth_layers = ocean_data.coordinates.depth
        num_layers = len(depth_layers)

        logger.info(f"Processing {num_layers} depth layers")
        logger.info(
            f"Depth range: {depth_layers[0]:.1f} - {depth_layers[-1]:.1f} m"
        )

        # Initialize progress tracking
        time_predictor = TimePredictor(num_layers)

        # Process depth layers
        volume_changes = []
        layer_metadata = []

        for i in range(num_layers):
            depth = depth_layers[i]

            # Calculate layer thickness
            if i < num_layers - 1:
                thickness = depth_layers[i + 1] - depth
            else:
                thickness = depth_layers[i] - depth_layers[i - 1]

            # Select GPU device
            device_id = self.gpu_manager.select_device(i)

            # Process layer
            vol_change, metadata = self.processor.process_layer(
                i, depth, thickness,
                gebco_data, ocean_data,
                device_id
            )

            volume_changes.append(vol_change)
            layer_metadata.append(metadata)

            # Update progress
            time_predictor.update()
            estimates = time_predictor.get_estimates()

            if (i + 1) % 10 == 0 or i == num_layers - 1:
                logger.info(
                    f"Progress: {i+1}/{num_layers} "
                    f"({estimates['progress_percent']:.1f}%) - "
                    f"ETA: {estimates['estimated_remaining_formatted']}"
                )

            # Memory cleanup
            if (i + 1) % self.config.compute.batch_size == 0:
                self.memory_monitor.check_and_cleanup()

        # Calculate total volume change
        volume_changes_array = np.array(volume_changes, dtype=np.float32)
        total_volume_change_km3 = np.nansum(volume_changes_array)

        # Calculate sea level rise
        sea_level_rise_m = (total_volume_change_km3 * 1e9) / ocean_surface_area_m2
        sea_level_rise_mm = sea_level_rise_m * 1000

        # Estimate total ocean volume (rough approximation)
        total_ocean_volume_km3 = ocean_surface_area_km2 * (depth_layers[-1] / 1000)

        # Create result object
        result = AnalysisResult(
            total_volume_change_km3=total_volume_change_km3,
            sea_level_rise_mm=sea_level_rise_mm,
            ocean_surface_area_km2=ocean_surface_area_km2,
            total_ocean_volume_km3=total_ocean_volume_km3,
            depth_layers=depth_layers,
            volume_changes_per_layer=volume_changes_array,
            metadata={'layer_details': layer_metadata}
        )

        # Calculate elapsed time
        elapsed_time = time.time() - start_time

        logger.info("=" * 70)
        logger.info("Analysis Complete")
        logger.info("=" * 70)
        logger.info(f"Total volume change: {total_volume_change_km3:.4f} km³")
        logger.info(f"Sea level rise: {sea_level_rise_mm:.4f} mm")
        logger.info(f"Total time: {elapsed_time:.1f} seconds")
        logger.info("=" * 70)

        # Write outputs
        self._write_outputs(result)

        return result

    def _write_outputs(self, result: AnalysisResult):
        """Write all outputs

        Args:
            result: Analysis result
        """
        logger.info("Writing outputs...")

        # Write summary
        self.result_writer.write_summary(result)

        # Write detailed results
        self.result_writer.write_detailed_results(
            result,
            include_arrays=self.config.output.save_intermediate
        )

        # Write text report
        self.result_writer.write_text_report(result)

        # Write CSV files
        if self.config.output.csv_output:
            self.csv_writer.write_depth_profile(result)
            self.csv_writer.write_summary_csv(result)

        # Generate plots
        if self.visualizer:
            self.visualizer.generate_all_plots(result)

        logger.info(f"All outputs saved to {self.config.output.output_dir}")
