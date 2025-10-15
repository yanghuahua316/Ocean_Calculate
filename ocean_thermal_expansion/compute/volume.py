"""Volume calculation module"""

import logging
import numpy as np
import torch

logger = logging.getLogger(__name__)


class VolumeCalculator:
    """Ocean volume calculator"""

    def __init__(self, earth_radius: float = 6371000):
        self.earth_radius = earth_radius

    def calculate_on_gpu(
        self,
        bathymetry: np.ndarray,
        depth: float,
        thickness: float,
        base_area: float,
        lat_corrections: np.ndarray,
        device_id: int
    ) -> np.ndarray:
        """Calculate volume on GPU

        Args:
            bathymetry: Bathymetry data
            depth: Depth layer depth
            thickness: Layer thickness
            base_area: Base pixel area
            lat_corrections: Latitude correction factors
            device_id: GPU device ID

        Returns:
            Volume for each pixel
        """
        torch.cuda.set_device(device_id)

        try:
            # Ensure data contiguity
            bathymetry = np.ascontiguousarray(bathymetry)
            lat_corrections = np.ascontiguousarray(lat_corrections)

            # Convert to tensors
            bathy_tensor = torch.from_numpy(bathymetry).cuda(device_id, non_blocking=True)
            lat_corr_tensor = torch.from_numpy(lat_corrections).cuda(device_id, non_blocking=True)

            # Get shape
            lat_size, lon_size = bathy_tensor.shape

            # Expand latitude correction
            lat_corr_expanded = lat_corr_tensor.unsqueeze(1).expand(lat_size, lon_size)

            # Calculate area
            areas = base_area * lat_corr_expanded

            # Seafloor depth (absolute value)
            seafloor_depths = torch.abs(bathy_tensor)

            # Valid depth mask
            ocean_mask = ~torch.isnan(bathy_tensor)
            valid_depth_mask = (depth < seafloor_depths) & ocean_mask

            # Calculate effective thickness
            depth_tensor = torch.tensor(depth, device=f'cuda:{device_id}')
            thickness_tensor = torch.tensor(thickness, device=f'cuda:{device_id}')

            effective_thickness = torch.clamp(
                torch.minimum(thickness_tensor, seafloor_depths - depth_tensor),
                min=0
            )

            # Calculate volume
            volumes = torch.where(
                valid_depth_mask,
                areas * effective_thickness,
                torch.tensor(0.0, device=f'cuda:{device_id}')
            )

            result = volumes.cpu().numpy().astype(np.float32)

            # Clean GPU memory
            del bathy_tensor, lat_corr_tensor, lat_corr_expanded, areas
            del seafloor_depths, valid_depth_mask, effective_thickness, volumes
            del depth_tensor, thickness_tensor
            torch.cuda.empty_cache()

            return result

        except Exception as e:
            logger.error(f"GPU{device_id} volume calculation failed: {e}")
            torch.cuda.empty_cache()
            return np.zeros_like(bathymetry, dtype=np.float32)
