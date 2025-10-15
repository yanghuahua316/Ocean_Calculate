"""Depth layer processor - Process individual depth layers"""

import logging
from typing import Optional

import numpy as np

from ..compute import (
    GPUInterpolator,
    VolumeCalculator,
    ThermalExpansionCalculator
)
from ..data.models import GEBCOData, OceanDataset, Coordinates

logger = logging.getLogger(__name__)


class DepthLayerProcessor:
    """Processor for individual depth layers"""

    def __init__(
        self,
        gpu_interpolator: GPUInterpolator,
        volume_calculator: VolumeCalculator,
        thermal_calculator: ThermalExpansionCalculator
    ):
        """Initialize depth layer processor

        Args:
            gpu_interpolator: GPU interpolator instance
            volume_calculator: Volume calculator instance
            thermal_calculator: Thermal expansion calculator instance
        """
        self.interpolator = gpu_interpolator
        self.volume_calc = volume_calculator
        self.thermal_calc = thermal_calculator

    def process_layer(
        self,
        depth_idx: int,
        depth: float,
        thickness: float,
        gebco_data: GEBCOData,
        ocean_data: OceanDataset,
        device_id: int
    ) -> tuple[float, dict]:
        """Process a single depth layer

        Args:
            depth_idx: Depth layer index
            depth: Depth value in meters
            thickness: Layer thickness in meters
            gebco_data: GEBCO bathymetry data
            ocean_data: Ocean temperature and salinity data
            device_id: GPU device ID

        Returns:
            (volume_change_km3, metadata_dict)
        """
        try:
            logger.debug(
                f"Processing layer {depth_idx}: depth={depth}m, "
                f"thickness={thickness}m on GPU{device_id}"
            )

            # Extract data for this depth layer
            temp_2008 = ocean_data.temperature_2008[depth_idx]
            temp_2024 = ocean_data.temperature_2024[depth_idx]
            salt_2008 = ocean_data.salinity_2008[depth_idx]
            salt_2024 = ocean_data.salinity_2024[depth_idx]

            # Interpolate to GEBCO grid
            temp_2008_interp = self.interpolator.interpolate(
                temp_2008,
                ocean_data.coordinates.lat,
                ocean_data.coordinates.lon,
                gebco_data.lats,
                gebco_data.lons,
                device_id
            )

            temp_2024_interp = self.interpolator.interpolate(
                temp_2024,
                ocean_data.coordinates.lat,
                ocean_data.coordinates.lon,
                gebco_data.lats,
                gebco_data.lons,
                device_id
            )

            salt_2008_interp = self.interpolator.interpolate(
                salt_2008,
                ocean_data.coordinates.lat,
                ocean_data.coordinates.lon,
                gebco_data.lats,
                gebco_data.lons,
                device_id
            )

            salt_2024_interp = self.interpolator.interpolate(
                salt_2024,
                ocean_data.coordinates.lat,
                ocean_data.coordinates.lon,
                gebco_data.lats,
                gebco_data.lons,
                device_id
            )

            # Calculate volumes
            volumes = self.volume_calc.calculate_on_gpu(
                gebco_data.bathymetry,
                depth,
                thickness,
                gebco_data.base_area,
                gebco_data.lat_corrections,
                device_id
            )

            # Validate interpolation
            valid_count = np.sum(
                ~np.isnan(temp_2008_interp) &
                ~np.isnan(temp_2024_interp) &
                ~np.isnan(salt_2008_interp) &
                ~np.isnan(salt_2024_interp)
            )

            if valid_count < 100:
                logger.warning(
                    f"Layer {depth_idx} ({depth}m): insufficient valid data "
                    f"({valid_count} cells)"
                )
                return np.nan, {
                    'depth_m': depth,
                    'thickness_m': thickness,
                    'valid_cells': 0,
                    'status': 'insufficient_data'
                }

            # Calculate thermal expansion
            volume_changes = self.thermal_calc.calculate(
                temp_2008_interp,
                temp_2024_interp,
                salt_2008_interp,
                salt_2024_interp,
                depth,
                volumes,
                gebco_data.lats,
                gebco_data.lons
            )

            # Sum volume changes
            total_volume_change_m3 = np.nansum(volume_changes)
            total_volume_change_km3 = total_volume_change_m3 / 1e9

            # Metadata
            metadata = {
                'depth_m': depth,
                'thickness_m': thickness,
                'valid_cells': int(valid_count),
                'volume_change_km3': float(total_volume_change_km3),
                'mean_temp_2008': float(np.nanmean(temp_2008_interp)),
                'mean_temp_2024': float(np.nanmean(temp_2024_interp)),
                'mean_salt_2008': float(np.nanmean(salt_2008_interp)),
                'mean_salt_2024': float(np.nanmean(salt_2024_interp)),
                'status': 'success'
            }

            logger.debug(
                f"Layer {depth_idx} ({depth}m): "
                f"volume change = {total_volume_change_km3:.6f} km³"
            )

            return total_volume_change_km3, metadata

        except Exception as e:
            logger.error(f"Failed to process layer {depth_idx} ({depth}m): {e}")
            return np.nan, {
                'depth_m': depth,
                'thickness_m': thickness,
                'valid_cells': 0,
                'status': f'error: {str(e)}'
            }
