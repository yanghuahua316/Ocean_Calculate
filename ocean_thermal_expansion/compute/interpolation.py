"""GPU/CPU interpolation algorithm implementation"""

import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

logger = logging.getLogger(__name__)


class GPUInterpolator:
    """GPU-accelerated bilinear interpolation"""

    def __init__(self, use_mixed_precision: bool = True):
        """Initialize GPU interpolator

        Args:
            use_mixed_precision: Whether to use mixed precision computation
        """
        self.use_mixed_precision = use_mixed_precision

    def interpolate(
        self,
        data: np.ndarray,
        source_lats: np.ndarray,
        source_lons: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        device_id: int
    ) -> np.ndarray:
        """GPU bilinear interpolation

        Args:
            data: Source data (lat, lon)
            source_lats: Source latitude array
            source_lons: Source longitude array
            target_lats: Target latitude array
            target_lons: Target longitude array
            device_id: GPU device ID

        Returns:
            Interpolated data array
        """
        torch.cuda.set_device(device_id)

        # Quick validation
        valid_count = np.sum(~np.isnan(data))
        if valid_count < 100:
            logger.warning(
                f"GPU{device_id} insufficient valid data ({valid_count}), "
                "skipping interpolation"
            )
            return np.full(
                (len(target_lats), len(target_lons)),
                np.nan,
                dtype=np.float32
            )

        try:
            with autocast(enabled=self.use_mixed_precision):
                # Ensure data contiguity
                data = np.ascontiguousarray(data)

                # Use half precision to reduce memory usage
                if self.use_mixed_precision:
                    data = data.astype(np.float16)

                # Convert to tensor and add batch and channel dimensions
                source_tensor = torch.from_numpy(data)\
                    .unsqueeze(0).unsqueeze(0)\
                    .cuda(device_id, non_blocking=True)

                # Normalize coordinates to [-1, 1]
                grid = self._create_normalized_grid(
                    source_lats, source_lons,
                    target_lats, target_lons,
                    device_id
                )

                # Perform interpolation
                result_tensor = F.grid_sample(
                    source_tensor, grid,
                    mode='bilinear',
                    padding_mode='border',
                    align_corners=True
                )

                # Convert back to numpy
                result = result_tensor.squeeze().cpu().numpy()

                # Clean GPU memory
                del source_tensor, result_tensor, grid
                torch.cuda.empty_cache()

                return result.astype(np.float32)

        except RuntimeError as e:
            if "out of memory" in str(e):
                logger.warning(
                    f"GPU{device_id} out of memory, "
                    "falling back to CPU interpolation"
                )
                torch.cuda.empty_cache()
                return self._cpu_fallback(
                    data, source_lats, source_lons,
                    target_lats, target_lons
                )
            else:
                logger.error(f"GPU{device_id} interpolation failed: {e}")
                torch.cuda.empty_cache()
                return np.full(
                    (len(target_lats), len(target_lons)),
                    np.nan,
                    dtype=np.float32
                )

    def _create_normalized_grid(
        self,
        source_lats: np.ndarray,
        source_lons: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        device_id: int
    ) -> torch.Tensor:
        """Create normalized grid coordinates

        Args:
            source_lats: Source latitude array
            source_lons: Source longitude array
            target_lats: Target latitude array
            target_lons: Target longitude array
            device_id: GPU device ID

        Returns:
            Normalized grid tensor
        """
        # Calculate source data range
        lat_min, lat_max = source_lats.min(), source_lats.max()
        lon_min, lon_max = source_lons.min(), source_lons.max()

        # Normalize target coordinates to [-1, 1]
        target_lat_norm = 2 * (target_lats - lat_min) / (lat_max - lat_min) - 1
        target_lon_norm = 2 * (target_lons - lon_min) / (lon_max - lon_min) - 1

        # Create grid
        lon_grid, lat_grid = np.meshgrid(
            target_lon_norm, target_lat_norm,
            indexing='xy'
        )

        # Stack and ensure contiguity
        if self.use_mixed_precision:
            grid_array = np.stack([lon_grid, lat_grid], axis=-1)\
                .astype(np.float16).copy()
        else:
            grid_array = np.stack([lon_grid, lat_grid], axis=-1)\
                .astype(np.float32).copy()

        # Convert to tensor
        grid = torch.from_numpy(grid_array)\
            .unsqueeze(0)\
            .cuda(device_id, non_blocking=True)

        return grid

    def _cpu_fallback(
        self,
        data: np.ndarray,
        source_lats: np.ndarray,
        source_lons: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray
    ) -> np.ndarray:
        """CPU fallback interpolation

        Args:
            data: Source data
            source_lats: Source latitude array
            source_lons: Source longitude array
            target_lats: Target latitude array
            target_lons: Target longitude array

        Returns:
            Interpolated data array
        """
        from scipy.interpolate import RegularGridInterpolator

        try:
            data = np.ascontiguousarray(data)

            valid_mask = ~np.isnan(data)
            if np.sum(valid_mask) < 100:
                return np.full(
                    (len(target_lats), len(target_lons)),
                    np.nan,
                    dtype=np.float32
                )

            # Fill NaN values
            filled_data = data.copy()
            if np.any(np.isnan(filled_data)):
                filled_data[np.isnan(filled_data)] = np.nanmean(filled_data)

            # Create interpolator
            interp_func = RegularGridInterpolator(
                (source_lats, source_lons),
                filled_data,
                bounds_error=False,
                fill_value=np.nan
            )

            # Create target grid points
            lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)
            points = np.column_stack((lat_grid.flatten(), lon_grid.flatten()))

            # Perform interpolation
            result_flat = interp_func(points)
            result = result_flat.reshape(lat_grid.shape)

            return result.astype(np.float32)

        except Exception as e:
            logger.error(f"CPU interpolation failed: {e}")
            return np.full(
                (len(target_lats), len(target_lons)),
                np.nan,
                dtype=np.float32
            )
